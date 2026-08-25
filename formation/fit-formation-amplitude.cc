// Isospin partial-wave amplitude fit for K- p -> Sigma pi.
//
// This is deliberately separate from fit-formation-global.cc.  The older
// macro fits Legendre moments phenomenologically; this macro constructs
// complex spin-nonflip/spin-flip amplitudes and projects I=0,1 amplitudes onto
// the three measured charge channels before calculating d sigma / d Omega.
//
// Run from formation/:
//   root -l -b -q 'fit-formation-amplitude.cc()'

#include <Math/Factory.h>
#include <Math/Functor.h>
#include <Math/Minimizer.h>

#include <TCanvas.h>
#include <TDatime.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TKey.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TMath.h>
#include <TMarker.h>
#include <TNamed.h>
#include <TNtuple.h>
#include <TParameter.h>
#include <TPaveText.h>
#include <TString.h>
#include <TStyle.h>
#include <TSystem.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace FormationAmplitude {

constexpr int kNChannels = 3;
constexpr int kNParameters = 23;
constexpr double kW0 = 1.67;                 // background expansion point [GeV]
constexpr double kEnergyScale = 0.10;        // makes slopes naturally sized
constexpr double kBarrierRadius = 4.0;       // GeV^-1 (~0.8 fm), fixed in v1
constexpr double kFallbackYError = 0.02;      // legacy zero-error points [mb/sr]

// Particle masses [GeV].
constexpr double kMassKMinus = 0.493677;
constexpr double kMassProton = 0.9382720813;
constexpr double kMassSigmaPlus = 1.18937;
constexpr double kMassSigmaMinus = 1.197449;
constexpr double kMassSigma0 = 1.192642;
constexpr double kMassPiCharged = 0.13957039;
constexpr double kMassPi0 = 0.1349768;

// Kamano-inspired Model-A prior used only for pole mass and total width.
// Residues are not used until amplitude normalization conventions are matched.
constexpr double kKamanoMass = 1.669;
constexpr double kKamanoMassError = 0.007;
constexpr double kKamanoWidth = 0.064;
constexpr double kKamanoWidthError = 0.012;
constexpr double kBranchKbarN = 0.121;
constexpr double kBranchSigmaPi = 0.465;
constexpr double kBranchOther = 1.0-kBranchKbarN-kBranchSigmaPi;

// Broad PDG-2025 constraints for the conventional Sigma(1660) Breit-Wigner
// parameters.  They intentionally encode the quoted ranges, rather than a
// precision measurement: M=1640--1680 MeV and Gamma=100--300 MeV.
constexpr double kSigma1660Mass = 1.660;
constexpr double kSigma1660MassError = 0.020;
constexpr double kSigma1660Width = 0.200;
constexpr double kSigma1660WidthError = 0.100;
constexpr double kSigma1660BranchKbarN = 0.10;
constexpr double kSigma1660BranchSigmaPi = 0.37;
constexpr double kSigma1660BranchOther =
  1.0-kSigma1660BranchKbarN-kSigma1660BranchSigmaPi;

enum Channel { SigmaPlusPiMinus=0, SigmaMinusPiPlus=1, Sigma0Pi0=2 };

const char *kChannelTag[kNChannels] = {
  "SigmaPlusPiMinus", "SigmaMinusPiPlus", "Sigma0Pi0"
};
const char *kChannelRootLabel[kNChannels] = {
  "#Sigma^{+}#pi^{-}", "#Sigma^{-}#pi^{+}", "#Sigma^{0}#pi^{0}"
};
const char *kInputFile[kNChannels] = {
  "SigmaPlusPiMinus.root", "SigmaMinusPiPlus.root", "Sigma0Pi0.root"
};

enum Parameter {
  Mass=0, Width, ResonanceMagnitude, ResonancePhase,
  S01Real, S01SlopeReal, S01SlopeImag,
  D03Real, D03Imag,
  S11Real, S11Imag, S11SlopeReal, S11SlopeImag,
  D13BackgroundReal, D13BackgroundImag,
  P01Real, P01Imag,
  P11BackgroundReal, P11BackgroundImag,
  Sigma1660Mass, Sigma1660Width, Sigma1660Magnitude, Sigma1660Phase
};

const char *kParameterName[kNParameters] = {
  "M", "Gamma", "g_D13", "phi_D13",
  "S01_Re", "S01_slope_Re", "S01_slope_Im",
  "D03_Re", "D03_Im",
  "S11_Re", "S11_Im", "S11_slope_Re", "S11_slope_Im",
  "D13_bg_Re", "D13_bg_Im",
  "P01_Re", "P01_Im", "P11_bg_Re", "P11_bg_Im",
  "M_1660", "Gamma_1660", "g_P11_1660", "phi_P11_1660"
};

struct DataSet {
  int channel = 0;
  int momentumMeV = 0;
  std::unique_ptr<TGraphErrors> graph;
};

struct SpinAmplitude {
  std::complex<double> nonFlip{0.0,0.0};
  std::complex<double> flip{0.0,0.0};
};

struct FitResult {
  bool valid = false;
  int minimizerStatus = -1;
  double chi2Data = std::numeric_limits<double>::infinity();
  double chi2Prior = 0.0;
  int ndf = 0;
  std::vector<double> parameter;
  std::vector<double> error;
};

struct TrialResult {
  int start = 0;
  bool converged = false;
  int status = -1;
  double chi2Data = 0.0;
  double chi2Prior = 0.0;
  double mass = 0.0;
  double width = 0.0;
  double mass1660 = 0.0;
  double width1660 = 0.0;
};

double BreakupMomentum(double W, double m1, double m2) {
  if(W<=0.0 || W<m1+m2) return 0.0;
  const double a=W*W-(m1+m2)*(m1+m2);
  const double b=W*W-(m1-m2)*(m1-m2);
  return std::sqrt(std::max(0.0,a*b))/(2.0*W);
}

double WFromBeamMomentum(int momentumMeV) {
  const double p=1.0e-3*momentumMeV;
  const double energyK=std::sqrt(p*p+kMassKMinus*kMassKMinus);
  return std::sqrt(kMassProton*kMassProton+kMassKMinus*kMassKMinus
                   +2.0*kMassProton*energyK);
}

double FinalMomentum(int channel, double W) {
  if(channel==SigmaPlusPiMinus)
    return BreakupMomentum(W,kMassSigmaPlus,kMassPiCharged);
  if(channel==SigmaMinusPiPlus)
    return BreakupMomentum(W,kMassSigmaMinus,kMassPiCharged);
  return BreakupMomentum(W,kMassSigma0,kMassPi0);
}

double InitialMomentum(double W) {
  return BreakupMomentum(W,kMassKMinus,kMassProton);
}

double LegendreP2(double x) { return 0.5*(3.0*x*x-1.0); }

// Associated Legendre P_2^1 with the Condon-Shortley sign.
double AssociatedLegendreP21(double x) {
  return -3.0*x*std::sqrt(std::max(0.0,1.0-x*x));
}

// Associated Legendre P_1^1 with the Condon-Shortley sign.
double AssociatedLegendreP11(double x) {
  return -std::sqrt(std::max(0.0,1.0-x*x));
}

double PWaveWidthScale(double momentum, double referenceMomentum,
                       double W, double poleMass) {
  if(momentum<=0.0 || referenceMomentum<=0.0 || W<=0.0) return 0.0;
  const double ratio=momentum/referenceMomentum;
  const double z=momentum*kBarrierRadius;
  const double z0=referenceMomentum*kBarrierRadius;
  return std::pow(ratio,3)*(poleMass/W)*(z0*z0+1.0)/(z*z+1.0);
}

double DWaveWidthScale(double momentum, double referenceMomentum,
                       double W, double poleMass) {
  if(momentum<=0.0 || referenceMomentum<=0.0 || W<=0.0) return 0.0;
  const double ratio=momentum/referenceMomentum;
  const double z=momentum*kBarrierRadius;
  const double z0=referenceMomentum*kBarrierRadius;
  const double blattRatio=(z0*z0*z0*z0+3.0*z0*z0+9.0)
                         /(z*z*z*z+3.0*z*z+9.0);
  return std::pow(ratio,5)*(poleMass/W)*blattRatio;
}

double EnergyDependentDWaveWidth(double W, double poleMass, double poleWidth) {
  const double k=BreakupMomentum(W,kMassKMinus,kMassProton);
  const double k0=BreakupMomentum(poleMass,kMassKMinus,kMassProton);
  const double averageSigma=(kMassSigmaPlus+kMassSigmaMinus+kMassSigma0)/3.0;
  const double averagePion=(2.0*kMassPiCharged+kMassPi0)/3.0;
  const double q=BreakupMomentum(W,averageSigma,averagePion);
  const double q0=BreakupMomentum(poleMass,averageSigma,averagePion);
  const double scaleK=DWaveWidthScale(k,k0,W,poleMass);
  const double scaleSigmaPi=DWaveWidthScale(q,q0,W,poleMass);
  return poleWidth*(kBranchKbarN*scaleK+kBranchSigmaPi*scaleSigmaPi
                    +kBranchOther);
}

std::complex<double> Sigma1670Pole(double W, const double *p) {
  const double mass=p[Mass];
  const double width=EnergyDependentDWaveWidth(W,mass,p[Width]);
  const std::complex<double> denominator(mass*mass-W*W,-mass*width);
  const std::complex<double> coupling=
    std::polar(p[ResonanceMagnitude],p[ResonancePhase]);
  // Dimensionless BW normalized to i at W=M when Gamma(W)=Gamma_R.
  return coupling*(mass*p[Width])/denominator;
}


double EnergyDependentPWaveWidth(double W, double poleMass, double poleWidth) {
  const double k=BreakupMomentum(W,kMassKMinus,kMassProton);
  const double k0=BreakupMomentum(poleMass,kMassKMinus,kMassProton);
  const double averageSigma=(kMassSigmaPlus+kMassSigmaMinus+kMassSigma0)/3.0;
  const double averagePion=(2.0*kMassPiCharged+kMassPi0)/3.0;
  const double q=BreakupMomentum(W,averageSigma,averagePion);
  const double q0=BreakupMomentum(poleMass,averageSigma,averagePion);
  return poleWidth*(kSigma1660BranchKbarN*PWaveWidthScale(k,k0,W,poleMass)
    +kSigma1660BranchSigmaPi*PWaveWidthScale(q,q0,W,poleMass)
    +kSigma1660BranchOther);
}

std::complex<double> Sigma1660Pole(double W, const double *p) {
  const double mass=p[Sigma1660Mass];
  const double width=EnergyDependentPWaveWidth(W,mass,p[Sigma1660Width]);
  const std::complex<double> denominator(mass*mass-W*W,-mass*width);
  const std::complex<double> coupling=
    std::polar(p[Sigma1660Magnitude],p[Sigma1660Phase]);
  return coupling*(mass*p[Sigma1660Width])/denominator;
}

SpinAmplitude IsospinAmplitude(int isospin, double W, double x,
                               const double *p) {
  const double z=(W-kW0)/kEnergyScale;
  std::complex<double> sWave;
  std::complex<double> pWave;
  std::complex<double> dWave;
  if(isospin==0) {
    // The constant S01 phase defines the otherwise unobservable global phase.
    sWave={p[S01Real]+p[S01SlopeReal]*z,p[S01SlopeImag]*z};
    pWave={p[P01Real],p[P01Imag]};
    dWave={p[D03Real],p[D03Imag]};
  } else {
    sWave={p[S11Real]+p[S11SlopeReal]*z,
           p[S11Imag]+p[S11SlopeImag]*z};
    pWave=std::complex<double>(p[P11BackgroundReal],p[P11BackgroundImag])
          +Sigma1660Pole(W,p);
    dWave=std::complex<double>(p[D13BackgroundReal],p[D13BackgroundImag])
          +Sigma1670Pole(W,p);
  }

  // For spin-0 + spin-1/2 scattering:
  // F_l = [(l+1)T_l+ + l T_l-] P_l,
  // G_l = [T_l+ - T_l-] P_l^1.
  // S waves are T_0+; P01/P11 are T_1-; D03/D13 are T_2-.
  SpinAmplitude amplitude;
  amplitude.nonFlip=sWave+pWave*x+2.0*dWave*LegendreP2(x);
  amplitude.flip=-pWave*AssociatedLegendreP11(x)
                 -dWave*AssociatedLegendreP21(x);
  return amplitude;
}

SpinAmplitude ChargeAmplitude(int channel, double W, double x,
                              const double *p) {
  const SpinAmplitude i0=IsospinAmplitude(0,W,x,p);
  const SpinAmplitude i1=IsospinAmplitude(1,W,x,p);
  double c0=0.0,c1=0.0;
  // Convention:
  // A(+-)=-A0/sqrt(6)+A1/2; A(-+)=-A0/sqrt(6)-A1/2;
  // A(00)=+A0/sqrt(6). Overall convention phases are immaterial.
  if(channel==SigmaPlusPiMinus) { c0=-1.0/std::sqrt(6.0); c1=+0.5; }
  if(channel==SigmaMinusPiPlus) { c0=-1.0/std::sqrt(6.0); c1=-0.5; }
  if(channel==Sigma0Pi0)        { c0=+1.0/std::sqrt(6.0); c1= 0.0; }
  return {c0*i0.nonFlip+c1*i1.nonFlip,c0*i0.flip+c1*i1.flip};
}

double DifferentialCrossSection(int channel, int momentumMeV, double x,
                                const double *p) {
  const double W=WFromBeamMomentum(momentumMeV);
  const double k=InitialMomentum(W);
  const double q=FinalMomentum(channel,W);
  if(k<=0.0 || q<=0.0) return 0.0;
  const SpinAmplitude a=ChargeAmplitude(channel,W,x,p);
  return (q/k)*(std::norm(a.nonFlip)+std::norm(a.flip));
}

std::vector<DataSet> LoadData() {
  TString dataDirectory="../data";
  if(gSystem->AccessPathName(dataDirectory)) dataDirectory="data";
  std::vector<DataSet> data;
  for(int channel=0;channel<kNChannels;++channel) {
    const TString path=Form("%s/%s",dataDirectory.Data(),kInputFile[channel]);
    TFile input(path,"READ");
    if(input.IsZombie()) throw std::runtime_error(Form("cannot open %s",path.Data()));
    TIter next(input.GetListOfKeys());
    while(auto *key=dynamic_cast<TKey*>(next())) {
      int momentum=0;
      if(std::sscanf(key->GetName(),"dsdO_%dMeVc",&momentum)!=1) continue;
      auto *source=dynamic_cast<TGraphErrors*>(input.Get(key->GetName()));
      if(!source) continue;
      DataSet set;
      set.channel=channel;
      set.momentumMeV=momentum;
      set.graph.reset(static_cast<TGraphErrors*>(
        source->Clone(Form("data_%s_%dMeVc",kChannelTag[channel],momentum))));
      data.push_back(std::move(set));
    }
  }
  std::sort(data.begin(),data.end(),[](const DataSet &a,const DataSet &b){
    if(a.channel!=b.channel) return a.channel<b.channel;
    return a.momentumMeV<b.momentumMeV;
  });
  return data;
}

class Objective {
public:
  Objective(const std::vector<DataSet> &data, bool usePrior)
    : data_(data), usePrior_(usePrior) {}

  double DataChi2(const double *p) const {
    double chi2=0.0;
    for(const auto &set:data_) {
      for(int i=0;i<set.graph->GetN();++i) {
        double x=0.0,y=0.0;
        set.graph->GetPoint(i,x,y);
        double ey=set.graph->GetErrorY(i);
        if(!(ey>0.0)) ey=kFallbackYError;
        const double prediction=DifferentialCrossSection(
          set.channel,set.momentumMeV,x,p);
        const double pull=(y-prediction)/ey;
        chi2+=pull*pull;
      }
    }
    return chi2;
  }

  double PriorChi2(const double *p) const {
    if(!usePrior_) return 0.0;
    const double massPull=(p[Mass]-kKamanoMass)/kKamanoMassError;
    const double widthPull=(p[Width]-kKamanoWidth)/kKamanoWidthError;
    const double mass1660Pull=
      (p[Sigma1660Mass]-kSigma1660Mass)/kSigma1660MassError;
    const double width1660Pull=
      (p[Sigma1660Width]-kSigma1660Width)/kSigma1660WidthError;
    return massPull*massPull+widthPull*widthPull
           +mass1660Pull*mass1660Pull+width1660Pull*width1660Pull;
  }

  double operator()(const double *p) const { return DataChi2(p)+PriorChi2(p); }

private:
  const std::vector<DataSet> &data_;
  bool usePrior_;
};

double ChannelChi2(const std::vector<DataSet> &data,const FitResult &fit,
                   int channel) {
  double chi2=0.0;
  for(const auto &set:data) if(set.channel==channel) {
    for(int i=0;i<set.graph->GetN();++i) {
      double x=0.0,y=0.0;
      set.graph->GetPoint(i,x,y);
      double ey=set.graph->GetErrorY(i);
      if(!(ey>0.0)) ey=kFallbackYError;
      const double prediction=DifferentialCrossSection(
        set.channel,set.momentumMeV,x,fit.parameter.data());
      const double pull=(y-prediction)/ey;
      chi2+=pull*pull;
    }
  }
  return chi2;
}

void ConfigureParameter(ROOT::Math::Minimizer &minimizer, int id,
                        double value) {
  auto limited=[&](double step,double low,double high){
    minimizer.SetLimitedVariable(id,kParameterName[id],value,step,low,high);
  };
  switch(id) {
    case Mass: limited(0.001,1.63,1.72); break;
    case Width: limited(0.002,0.01,0.20); break;
    case ResonanceMagnitude: limited(0.02,0.0,5.0); break;
    case ResonancePhase: limited(0.03,-TMath::Pi(),TMath::Pi()); break;
    // Bounds are deliberately wider than the PDG prior so a boundary cannot
    // masquerade as a measured Sigma(1660) mass.
    case Sigma1660Mass: limited(0.002,1.55,1.85); break;
    case Sigma1660Width: limited(0.005,0.05,0.80); break;
    case Sigma1660Magnitude: limited(0.02,0.0,5.0); break;
    case Sigma1660Phase: limited(0.03,-TMath::Pi(),TMath::Pi()); break;
    case S01Real: limited(0.02,0.001,5.0); break;
    case S01SlopeReal: case S01SlopeImag:
    case S11SlopeReal: case S11SlopeImag:
      limited(0.02,-5.0,5.0); break;
    default: limited(0.02,-5.0,5.0); break;
  }
}

std::array<double,kNParameters> StartingPoint(int start,std::mt19937 &engine) {
  std::array<double,kNParameters> p{};
  if(start==0) {
    p={1.669,0.064,0.45,0.0,
       0.70,0.0,0.0, 0.05,0.0,
       0.70,0.0,0.0,0.0, 0.05,0.0,
       0.05,0.0, 0.05,0.0, 1.660,0.200,0.30,0.0};
    return p;
  }
  auto uniform=[&](double low,double high){
    return std::uniform_real_distribution<double>(low,high)(engine);
  };
  p[Mass]=uniform(1.635,1.715);
  p[Width]=uniform(0.02,0.16);
  p[ResonanceMagnitude]=uniform(0.05,1.5);
  p[ResonancePhase]=uniform(-TMath::Pi(),TMath::Pi());
  p[S01Real]=uniform(0.1,1.5);
  for(int i=S01SlopeReal;i<=P11BackgroundImag;++i)
    p[i]=uniform(-0.8,0.8);
  p[Sigma1660Mass]=uniform(1.58,1.78);
  p[Sigma1660Width]=uniform(0.08,0.60);
  p[Sigma1660Magnitude]=uniform(0.05,1.5);
  p[Sigma1660Phase]=uniform(-TMath::Pi(),TMath::Pi());
  return p;
}

FitResult Fit(const std::vector<DataSet> &data,int numberOfStarts,
              bool useKamanoPrior,std::vector<TrialResult> *trials=nullptr) {
  Objective objective(data,useKamanoPrior);
  ROOT::Math::Functor function(objective,kNParameters);
  std::mt19937 engine(1670);
  FitResult best;

  for(int start=0;start<std::max(1,numberOfStarts);++start) {
    auto minimizer=std::unique_ptr<ROOT::Math::Minimizer>(
      ROOT::Math::Factory::CreateMinimizer("Minuit2","Migrad"));
    minimizer->SetFunction(function);
    minimizer->SetMaxFunctionCalls(300000);
    minimizer->SetMaxIterations(30000);
    minimizer->SetTolerance(1.0e-5);
    minimizer->SetStrategy(1);
    minimizer->SetPrintLevel(0);
    const auto initial=StartingPoint(start,engine);
    for(int id=0;id<kNParameters;++id)
      ConfigureParameter(*minimizer,id,initial[id]);

    const bool ok=minimizer->Minimize();
    const double total=minimizer->MinValue();
    TrialResult trial;
    trial.start=start;
    trial.converged=ok;
    trial.status=minimizer->Status();
    trial.chi2Data=objective.DataChi2(minimizer->X());
    trial.chi2Prior=objective.PriorChi2(minimizer->X());
    trial.mass=minimizer->X()[Mass];
    trial.width=minimizer->X()[Width];
    trial.mass1660=minimizer->X()[Sigma1660Mass];
    trial.width1660=minimizer->X()[Sigma1660Width];
    if(trials) trials->push_back(trial);
    std::cout << "[START " << std::setw(2) << start << "] status="
              << (ok?"OK":"FAIL") << " total chi2=" << total << std::endl;
    if(!std::isfinite(total) || total>=best.chi2Data+best.chi2Prior) continue;

    best.valid=ok;
    best.minimizerStatus=minimizer->Status();
    best.parameter.assign(minimizer->X(),minimizer->X()+kNParameters);
    best.error.assign(minimizer->Errors(),minimizer->Errors()+kNParameters);
    best.chi2Data=objective.DataChi2(best.parameter.data());
    best.chi2Prior=objective.PriorChi2(best.parameter.data());
    int points=0;
    for(const auto &set:data) points+=set.graph->GetN();
    best.ndf=points-kNParameters;
  }
  if(best.parameter.empty()) throw std::runtime_error("all amplitude fits failed");
  return best;
}

void WriteMultiStartDiagnostics(const std::vector<TrialResult> &trials,
                                const FitResult &best) {
  if(trials.empty()) return;
  double minimum=std::numeric_limits<double>::infinity();
  double maximum=-std::numeric_limits<double>::infinity();
  for(const auto &trial:trials) {
    const double total=trial.chi2Data+trial.chi2Prior;
    if(!std::isfinite(total)) continue;
    minimum=std::min(minimum,total);
    maximum=std::max(maximum,total);
  }
  if(!(maximum>minimum)) maximum=minimum+1.0;
  const double margin=0.05*(maximum-minimum);

  TH1D distribution("h_multistart_chi2",
    "Multi-start final #chi^{2};final #chi^{2}_{total};number of starts",
    50,minimum-margin,maximum+margin);
  TGraph chi2VsStart;
  chi2VsStart.SetName("g_chi2_vs_start");
  chi2VsStart.SetTitle("Final #chi^{2} by start;start index;#chi^{2}_{total}");
  TGraph massWidth;
  massWidth.SetName("g_mass_width_solutions");
  massWidth.SetTitle("Multi-start solution basins;M [GeV];#Gamma [GeV]");
  TGraph deltaVsMass;
  deltaVsMass.SetName("g_delta_chi2_vs_mass");
  deltaVsMass.SetTitle("Solution basins;M [GeV];#Delta#chi^{2}");
  TGraph massWidth1660;
  massWidth1660.SetName("g_mass_width_1660_solutions");
  massWidth1660.SetTitle("#Sigma(1660) solution basins;M_{1660} [GeV];#Gamma_{1660} [GeV]");
  TGraph deltaVsMass1660;
  deltaVsMass1660.SetName("g_delta_chi2_vs_mass_1660");
  deltaVsMass1660.SetTitle("#Sigma(1660) basins;M_{1660} [GeV];#Delta#chi^{2}");
  TGraph failed;
  failed.SetName("g_failed_starts");

  int point=0,failedPoint=0;
  for(const auto &trial:trials) {
    const double total=trial.chi2Data+trial.chi2Prior;
    if(!std::isfinite(total)) continue;
    distribution.Fill(total);
    chi2VsStart.SetPoint(point,trial.start,total);
    massWidth.SetPoint(point,trial.mass,trial.width);
    deltaVsMass.SetPoint(point,trial.mass,total-minimum);
    massWidth1660.SetPoint(point,trial.mass1660,trial.width1660);
    deltaVsMass1660.SetPoint(point,trial.mass1660,total-minimum);
    if(!trial.converged) failed.SetPoint(failedPoint++,trial.start,total);
    ++point;
  }
  chi2VsStart.SetMarkerStyle(20); chi2VsStart.SetMarkerSize(0.9);
  massWidth.SetMarkerStyle(20); massWidth.SetMarkerSize(0.9);
  deltaVsMass.SetMarkerStyle(20); deltaVsMass.SetMarkerSize(0.9);
  massWidth1660.SetMarkerStyle(20); massWidth1660.SetMarkerSize(0.9);
  deltaVsMass1660.SetMarkerStyle(20); deltaVsMass1660.SetMarkerSize(0.9);
  failed.SetMarkerStyle(24); failed.SetMarkerColor(kRed+1); failed.SetMarkerSize(1.2);

  TCanvas canvas("c_multistart","Amplitude multi-start diagnostics",1200,1000);
  canvas.Divide(2,3);
  canvas.cd(1); distribution.Draw("HIST");
  TLatex label;
  label.SetNDC(); label.SetTextSize(0.035);
  label.DrawLatex(0.16,0.86,Form("best #chi^{2}=%.2f",minimum));
  canvas.cd(2); chi2VsStart.Draw("AP"); failed.Draw("P SAME");
  canvas.cd(3); massWidth.Draw("AP");
  TMarker bestMarker(best.parameter[Mass],best.parameter[Width],29);
  bestMarker.SetMarkerColor(kRed+1); bestMarker.SetMarkerSize(2.0);
  bestMarker.Draw("SAME");
  canvas.cd(4); massWidth1660.Draw("AP");
  TMarker bestMarker1660(best.parameter[Sigma1660Mass],
                         best.parameter[Sigma1660Width],29);
  bestMarker1660.SetMarkerColor(kRed+1); bestMarker1660.SetMarkerSize(2.0);
  bestMarker1660.Draw("SAME");
  canvas.cd(5); deltaVsMass.Draw("AP"); gPad->SetLogy();
  canvas.cd(6); deltaVsMass1660.Draw("AP"); gPad->SetLogy();
  canvas.Print("Formation_Amplitude_MultiStart.pdf");

  TFile output("Formation_Amplitude_MultiStart.root","RECREATE");
  distribution.Write();
  chi2VsStart.Write();
  massWidth.Write();
  deltaVsMass.Write();
  massWidth1660.Write();
  deltaVsMass1660.Write();
  failed.Write();
  TNtuple table("multistart_trials","All amplitude-fit starts",
                "start:converged:status:chi2_data:chi2_prior:M:Gamma:M1660:Gamma1660");
  for(const auto &trial:trials)
    table.Fill(trial.start,trial.converged?1.0f:0.0f,trial.status,
               trial.chi2Data,trial.chi2Prior,trial.mass,trial.width,
               trial.mass1660,trial.width1660);
  table.Write();
  output.Close();
}

std::unique_ptr<TH2D> ProfileMassWidth(
    const std::vector<DataSet> &data,const FitResult &best,bool usePrior,
    int massParameter,int widthParameter,const char *name,const char *title,
    int bins,double massLow,double massHigh,double widthLow,double widthHigh) {
  Objective objective(data,usePrior);
  ROOT::Math::Functor function(objective,kNParameters);
  auto histogram=std::make_unique<TH2D>(name,title,bins,massLow,massHigh,
                                        bins,widthLow,widthHigh);
  histogram->SetDirectory(nullptr);
  for(int ix=1;ix<=bins;++ix) {
    std::cout << "[PROFILE " << name << "] mass row " << ix << "/"
              << bins << std::endl;
    for(int iy=1;iy<=bins;++iy) {
      const double scanMass=histogram->GetXaxis()->GetBinCenter(ix);
      const double scanWidth=histogram->GetYaxis()->GetBinCenter(iy);
      auto minimizer=std::unique_ptr<ROOT::Math::Minimizer>(
        ROOT::Math::Factory::CreateMinimizer("Minuit2","Migrad"));
      minimizer->SetFunction(function);
      minimizer->SetMaxFunctionCalls(50000);
      minimizer->SetMaxIterations(10000);
      minimizer->SetTolerance(5.0e-4);
      minimizer->SetStrategy(0);
      minimizer->SetPrintLevel(0);
      for(int id=0;id<kNParameters;++id)
        ConfigureParameter(*minimizer,id,best.parameter[id]);
      minimizer->SetFixedVariable(massParameter,kParameterName[massParameter],
                                  scanMass);
      minimizer->SetFixedVariable(widthParameter,kParameterName[widthParameter],
                                  scanWidth);
      minimizer->Minimize();
      const double value=minimizer->MinValue();
      histogram->SetBinContent(ix,iy,std::isfinite(value)?value:1.0e12);
    }
  }
  return histogram;
}

void WriteProfileMaps(const std::vector<DataSet> &data,const FitResult &best,
                      bool usePrior,int bins) {
  bins=std::max(5,bins);
  auto raw1670=ProfileMassWidth(data,best,usePrior,Mass,Width,
    "h_profile_chi2_1670",
    "#Sigma(1670) profile #chi^{2};M_{1670} [GeV];#Gamma_{1670} [GeV]",
    bins,1.64,1.71,0.02,0.13);
  auto raw1660=ProfileMassWidth(data,best,usePrior,Sigma1660Mass,Sigma1660Width,
    "h_profile_chi2_1660",
    "#Sigma(1660) profile #chi^{2};M_{1660} [GeV];#Gamma_{1660} [GeV]",
    bins,1.60,1.76,0.10,0.70);

  const double scannedMinimum=std::min(raw1670->GetMinimum(),raw1660->GetMinimum());
  const double reference=std::min(best.chi2Data+best.chi2Prior,scannedMinimum);
  auto delta1670=std::unique_ptr<TH2D>(static_cast<TH2D*>(
    raw1670->Clone("h_profile_delta_chi2_1670")));
  auto delta1660=std::unique_ptr<TH2D>(static_cast<TH2D*>(
    raw1660->Clone("h_profile_delta_chi2_1660")));
  for(auto *histogram:{delta1670.get(),delta1660.get()}) {
    histogram->SetTitle(TString(histogram->GetTitle()).ReplaceAll(
      "profile #chi^{2}","profile #Delta#chi^{2}"));
    for(int ix=1;ix<=histogram->GetNbinsX();++ix)
      for(int iy=1;iy<=histogram->GetNbinsY();++iy)
        histogram->SetBinContent(ix,iy,
          std::max(0.0,histogram->GetBinContent(ix,iy)-reference));
  }

  TFile output("Formation_Amplitude_Profile_Chi2.root","RECREATE");
  raw1670->Write(); raw1660->Write();
  delta1670->Write(); delta1660->Write();
  TParameter<double>("profile_reference_chi2",reference).Write();
  output.Close();

  TCanvas canvas("c_profile_maps","Profile chi-square maps",1100,500);
  canvas.Divide(2,1);
  const double contourLevels[3]={2.30,6.18,11.83};
  int pad=1;
  for(auto *histogram:{delta1670.get(),delta1660.get()}) {
    canvas.cd(pad++);
    gPad->SetRightMargin(0.16);
    histogram->SetMinimum(0.0); histogram->SetMaximum(50.0);
    histogram->Draw("COLZ");
    auto contour=std::unique_ptr<TH2D>(static_cast<TH2D*>(
      histogram->Clone(Form("%s_contour",histogram->GetName()))));
    contour->SetContour(3,contourLevels);
    contour->SetLineColor(kWhite); contour->SetLineWidth(2);
    contour->Draw("CONT3 SAME");
    contour.release(); // owned by the canvas until it is printed
  }
  canvas.cd(1);
  TMarker marker1670(best.parameter[Mass],best.parameter[Width],29);
  marker1670.SetMarkerColor(kBlack); marker1670.SetMarkerSize(2.0);
  marker1670.Draw("SAME");
  canvas.cd(2);
  TMarker marker1660(best.parameter[Sigma1660Mass],
                     best.parameter[Sigma1660Width],29);
  marker1660.SetMarkerColor(kBlack); marker1660.SetMarkerSize(2.0);
  marker1660.Draw("SAME");
  canvas.Print("Formation_Amplitude_Profile_Chi2.pdf");
}

TGraph *MakeModelGraph(const DataSet &set,const FitResult &fit) {
  constexpr int n=401;
  auto *model=new TGraph(n);
  model->SetName(Form("model_%s_%dMeVc",kChannelTag[set.channel],set.momentumMeV));
  for(int i=0;i<n;++i) {
    const double x=-1.0+2.0*i/(n-1.0);
    model->SetPoint(i,x,DifferentialCrossSection(
      set.channel,set.momentumMeV,x,fit.parameter.data()));
  }
  model->SetLineColor(kRed+1);
  model->SetLineWidth(2);
  return model;
}

void DrawCover(TCanvas &canvas,const std::vector<DataSet> &data,
               const FitResult &fit,bool usePrior) {
  canvas.Clear();
  auto *text=new TPaveText(0.06,0.05,0.94,0.95,"NDC");
  text->SetBorderSize(0); text->SetFillColor(kWhite);
  text->SetTextAlign(12); text->SetTextFont(42); text->SetTextSize(0.024);
  TDatime now;
  int points=0; for(const auto &set:data) points+=set.graph->GetN();
  text->AddText("K^{-}p #rightarrow #Sigma#pi isospin partial-wave amplitude fit");
  text->AddText(Form("Generated: %s",now.AsSQLString()));
  text->AddText(Form("Data: %zu angular distributions, %d points, 3 charge channels",
                     data.size(),points));
  text->AddText("Waves: I=0 {S01,P01,D03}; I=1 {S11,P11,D13}");
  text->AddText("#Sigma(1660): I=1 P11 energy-dependent-width pole");
  text->AddText("#Sigma(1670): I=1 D13 energy-dependent-width pole");
  text->AddText(Form("External M/#Gamma Gaussian priors: %s",usePrior?"enabled":"disabled"));
  text->AddText(Form("#chi^{2}_{data}/ndf = %.2f/%d; #chi^{2}_{prior}=%.2f",
                     fit.chi2Data,fit.ndf,fit.chi2Prior));
  text->AddText(Form("Channel #chi^{2}: #Sigma^{+}#pi^{-}=%.1f, #Sigma^{-}#pi^{+}=%.1f, #Sigma^{0}#pi^{0}=%.1f",
    ChannelChi2(data,fit,SigmaPlusPiMinus),
    ChannelChi2(data,fit,SigmaMinusPiPlus),
    ChannelChi2(data,fit,Sigma0Pi0)));
  text->AddText("Best-fit parameters:");
  for(int i=0;i<kNParameters;i+=2) {
    TString line=Form("%s = %.6g #pm %.3g",kParameterName[i],
                      fit.parameter[i],fit.error[i]);
    if(i+1<kNParameters)
      line+=Form("       %s = %.6g #pm %.3g",kParameterName[i+1],
                 fit.parameter[i+1],fit.error[i+1]);
    text->AddText(line);
  }
  text->Draw();
  canvas.Modified(); canvas.Update();
}

void WritePdf(const std::vector<DataSet> &data,const FitResult &fit,
              bool usePrior) {
  const char *pdf="Formation_Amplitude_Fit.pdf";
  TCanvas canvas("c_amplitude_fit","Formation amplitude fit",800,650);
  canvas.Print(Form("%s[",pdf));
  DrawCover(canvas,data,fit,usePrior);
  canvas.Print(pdf);

  for(const auto &set:data) {
    canvas.Clear();
    canvas.SetTopMargin(0.11);
    auto *display=static_cast<TGraphErrors*>(set.graph->Clone("display_graph"));
    display->SetTitle(";cos#theta;d#sigma/d#Omega [mb/sr]");
    display->SetMarkerStyle(20); display->SetMarkerSize(0.85);
    display->SetMarkerColor(kBlack); display->SetLineColor(kBlack);
    display->SetMinimum(0.0); display->Draw("AP");
    auto model=std::unique_ptr<TGraph>(MakeModelGraph(set,fit));
    model->Draw("L SAME");
    TLegend legend(0.60,0.76,0.89,0.89);
    legend.SetBorderSize(0); legend.SetFillStyle(0);
    legend.AddEntry(display,"data","pe");
    legend.AddEntry(model.get(),"isospin amplitude fit","l");
    legend.Draw();
    // Draw an explicit NDC header instead of relying on the ROOT histogram
    // title; the user's global style intentionally has SetOptTitle(0).
    TLatex pageTitle;
    pageTitle.SetNDC();
    pageTitle.SetTextAlign(22);
    pageTitle.SetTextFont(42);
    pageTitle.SetTextSize(0.035);
    pageTitle.DrawLatex(0.50,0.955,
      Form("K^{-}p #rightarrow %s   |   p_{K^{-}} = %d MeV/c   |   W = %.4f GeV",
           kChannelRootLabel[set.channel],set.momentumMeV,
           WFromBeamMomentum(set.momentumMeV)));
    canvas.Print(pdf);
    delete display;
  }
  canvas.Print(Form("%s]",pdf));
}

void WriteRoot(const std::vector<DataSet> &data,const FitResult &fit,
               bool usePrior) {
  TFile output("Formation_Amplitude_Fit.root","RECREATE");
  TNamed model("model",
    "I=0:S01,P01,D03; I=1:S11,P11,D13; Sigma(1660) P11 and Sigma(1670) D13 poles");
  model.Write();
  TParameter<int>("use_Kamano_mass_width_prior",usePrior?1:0).Write();
  TParameter<double>("chi2_data",fit.chi2Data).Write();
  TParameter<double>("chi2_prior",fit.chi2Prior).Write();
  TParameter<int>("ndf",fit.ndf).Write();
  for(int i=0;i<kNParameters;++i) {
    TParameter<double>(kParameterName[i],fit.parameter[i]).Write();
    TParameter<double>(Form("%s_error",kParameterName[i]),fit.error[i]).Write();
  }
  for(int channel=0;channel<kNChannels;++channel) {
    auto *directory=output.mkdir(kChannelTag[channel]);
    directory->cd();
    for(const auto &set:data) if(set.channel==channel) {
      set.graph->Write();
      auto modelGraph=std::unique_ptr<TGraph>(MakeModelGraph(set,fit));
      modelGraph->Write();
    }
    output.cd();
  }
  output.Close();
}

void WriteSummary(const std::vector<DataSet> &data,const FitResult &fit,
                  int numberOfStarts,bool usePrior) {
  std::ofstream out("Formation_Amplitude_Fit_Summary.md");
  TDatime now;
  out << "# Formation amplitude fit result\n\n"
      << "- Generated: " << now.AsSQLString() << "\n"
      << "- Multi-start attempts: " << numberOfStarts << "\n"
      << "- Angular distributions: " << data.size() << "\n"
      << "- External mass/width priors: " << (usePrior?"enabled":"disabled") << "\n"
      << "- Data chi-square / ndf: " << fit.chi2Data << " / " << fit.ndf << "\n"
      << "- Prior chi-square: " << fit.chi2Prior << "\n"
      << "- Minimizer status: " << fit.minimizerStatus << "\n\n"
      << "## Channel chi-square\n\n"
      << "| Channel | Chi-square |\n|---|---:|\n"
      << "| Sigma+ pi- | " << ChannelChi2(data,fit,SigmaPlusPiMinus) << " |\n"
      << "| Sigma- pi+ | " << ChannelChi2(data,fit,SigmaMinusPiPlus) << " |\n"
      << "| Sigma0 pi0 | " << ChannelChi2(data,fit,Sigma0Pi0) << " |\n\n"
      << "| Parameter | Value | Error |\n|---|---:|---:|\n";
  for(int i=0;i<kNParameters;++i)
    out << "| " << kParameterName[i] << " | " << std::setprecision(9)
        << fit.parameter[i] << " | " << fit.error[i] << " |\n";
}

} // namespace FormationAmplitude

void fit_formation_amplitude(int numberOfStarts=24,
                             bool useKamanoMassWidthPrior=true,
                             bool writeProfileChi2Maps=true,
                             int profileGridBins=21) {
  using namespace FormationAmplitude;
  gStyle->SetOptStat(0);
  auto data=LoadData();
  int points=0; for(const auto &set:data) points+=set.graph->GetN();
  std::cout << "Loaded " << data.size() << " distributions and "
            << points << " points" << std::endl;
  std::vector<TrialResult> trials;
  const FitResult fit=Fit(data,numberOfStarts,useKamanoMassWidthPrior,&trials);
  std::cout << "Best amplitude fit: chi2_data/ndf=" << fit.chi2Data << "/"
            << fit.ndf << ", chi2_prior=" << fit.chi2Prior << std::endl;
  for(int i=0;i<kNParameters;++i)
    std::cout << "  " << kParameterName[i] << " = " << fit.parameter[i]
              << " +/- " << fit.error[i] << std::endl;
  WritePdf(data,fit,useKamanoMassWidthPrior);
  WriteMultiStartDiagnostics(trials,fit);
  if(writeProfileChi2Maps)
    WriteProfileMaps(data,fit,useKamanoMassWidthPrior,profileGridBins);
  WriteRoot(data,fit,useKamanoMassWidthPrior);
  WriteSummary(data,fit,numberOfStarts,useKamanoMassWidthPrior);
  std::cout << "Wrote amplitude-fit outputs, multi-start diagnostics and profiles"
            << std::endl;
}
