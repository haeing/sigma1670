// sigma1670_kamano_fit.cc
//
// ROOT macro for a simultaneous fit of the four digitized Timmermans
// angular distributions shown in sigma1670_crosssection.cc.
//
// Physics scope
// -------------
// H0 (one production component / one visible D13 state):
//   all decay channels share one production-angle shape; each data set has
//   its own normalization.
//
// H1 (two coherent production components):
//   a forward component and a backward component are coherently summed.
//   Their relative coupling can differ between Sigma pi and Lambda(1405) pi.
//   This is a phenomenological test for an additional production amplitude;
//   angular data alone do NOT prove a second S-matrix pole.
//
// Kamano constraints
// ------------------
// Model-A D13 pole: Re(MR)=1669 MeV, -Im(MR)=32 MeV, hence Gamma=64 MeV.
// B(Sigma pi)=46.5%.  R_{pi Sigma, Kbar N}=7.97 exp(-i21 deg) MeV.
// These values are recorded below and can be used as Gaussian priors when
// mass-dependent/absolutely normalized data are supplied.
//
// IMPORTANT: Kamano's (pi Sigma*) channels are pi Sigma(1385), not
// pi Lambda(1405).  Therefore Kamano does not supply a direct constraint on
// g_{Sigma(1670) -> Lambda(1405) pi}.  In the present angular-only fit, the
// pole mass and width are not identifiable and are not floated.
//
// Run:
//   root -l -q 'sigma1670_kamano_fit.cc()'
//
// Outputs:
//   sigma1670_fit_results.root
//   sigma1670_one_component.pdf
//   sigma1670_two_component.pdf
//   sigma1670_fit_summary.txt

#include <ROOT/Math/Factory.h>
#include <ROOT/Math/Minimizer.h>
#include <Math/Functor.h>

#include <TCanvas.h>
#include <TFile.h>
#include <TGraphErrors.h>
#include <TH1D.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TLine.h>
#include <TMath.h>
#include <TStyle.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace Sigma1670Fit {

struct KamanoConstraint {
  // Model A, Sigma(1669) D13
  double poleMassMeV       = 1669.0;
  double poleMassErrMeV    = 7.0;    // symmetrized quoted uncertainty
  double halfWidthMeV      = 32.0;   // -Im(M_R)
  double halfWidthErrMeV   = 6.0;    // approximate symmetrization
  double totalWidthMeV() const { return 2.0 * halfWidthMeV; }

  double brKbarN           = 0.121;
  double brSigmaPi         = 0.465;
  double brLambdaPi        = 0.058;
  double brPiSigmaStarS    = 0.309;  // pi Sigma(1385), L=0 channel
  double brPiSigmaStarD    = 0.044;  // pi Sigma(1385), L=2 channel

  double residueSigmaPiMagMeV = 7.97;
  double residueSigmaPiPhaseDeg = -21.0;
  double residueKbarNMagMeV = 4.13;
  double residueKbarNPhaseDeg = -20.0;
};

struct DataSet {
  std::string key;
  std::string title;
  bool lambda1405Pi = false;
  std::vector<double> x;
  std::vector<double> ex;
  std::vector<double> y;
  std::vector<double> ey;
};

static DataSet MakeData(const std::string& key,
                        const std::string& title,
                        bool lambda1405Pi,
                        const std::vector<double>& x,
                        const std::vector<double>& logy,
                        const std::vector<double>& xhigh,
                        const std::vector<double>& logyhigh,
                        int nUse = -1) {
  DataSet d;
  d.key = key;
  d.title = title;
  d.lambda1405Pi = lambda1405Pi;
  const int n = (nUse > 0) ? nUse : static_cast<int>(x.size());
  for (int i = 0; i < n; ++i) {
    const double yi = std::pow(10.0, logy.at(i));
    const double yhi = std::pow(10.0, logyhigh.at(i));
    double eyi = std::abs(yhi - yi);
    if (!(eyi > 0.0) || !std::isfinite(eyi)) eyi = std::max(0.2 * yi, 1e-3);
    d.x.push_back(x.at(i));
    d.ex.push_back(std::abs(xhigh.at(i) - x.at(i)));
    d.y.push_back(yi);
    d.ey.push_back(eyi);
  }
  return d;
}

static std::vector<DataSet> LoadTimmermansData() {
  std::vector<DataSet> out;

  // A: Lambda(1405) pi; original macro intentionally used the first 7 points.
  out.push_back(MakeData(
    "A", "(A)  #Lambda(1405)#pi  (#Sigma^{+}#pi^{-}#pi^{+}#pi^{-})", true,
    {-0.14539,0.745,0.81765,0.85653,0.89524,0.92334,0.9456,0.96385},
    {-0.62137,0.73587,1.04292,1.05148,1.37898,1.74843,1.67362,1.82057},
    {0.70316,0.79852,0.8343,0.88238,0.9119,0.93352,0.95652,0.9777},
    {-0.35972,0.84491,1.1765,1.22506,1.47622,1.82475,1.75902,1.88779},
    7));

  out.push_back(MakeData(
    "B", "(B)  #Sigma#pi  (#Sigma^{0}#pi^{+}#pi^{-})", false,
    {-0.98232,-0.95225,-0.8939,-0.74005,-0.51547,-0.29797,-0.09814,0.10345,0.28912,0.47303,0.6481,0.77719,0.84969,0.89744,0.9275,0.95049,0.96994},
    {1.28768,1.01382,0.76421,0.12976,0.16596,0.29575,0.33371,0.28501,0.27445,0.32628,0.43705,0.7125,0.94814,1.11447,1.29469,1.63956,1.38997},
    {-0.96286,-0.9328,-0.85146,-0.62157,-0.38992,-0.20601,0.00265,0.20955,0.37754,0.57029,0.73828,0.81786,0.87445,0.92042,0.93988,0.96286,0.99116},
    {1.40727,1.12821,0.88206,0.34466,0.3202,0.43613,0.44982,0.44272,0.43389,0.48746,0.58089,0.88234,1.09199,1.26872,1.4576,1.72621,1.45757}));

  out.push_back(MakeData(
    "C", "(C)  #Lambda(1405)#pi  (#Sigma^{-}#pi^{+}#pi^{+}#pi^{-})", true,
    {-0.25122,0.59649,0.74748,0.82361,0.86177,0.89955,0.93121,0.94923,0.96507,0.99235},
    {-0.57114,0.04227,0.36175,0.66717,1.05609,1.13804,1.41982,1.61325,1.70887,1.70245},
    {0.48739,0.69117,0.79058,0.83941,0.87543,0.92163,0.94384,0.95976,0.97664,1.00076},
    {-0.36931,0.1411,0.56569,0.85863,1.16327,1.26501,1.5187,1.69441,1.77859,1.78779}));

  out.push_back(MakeData(
    "D", "(D)  #Sigma#pi  (#Sigma^{+}#pi^{0}#pi^{-})", false,
    {-0.94546,-0.54045,-0.04792,0.20411,0.4028,0.60381,0.75251,0.82205,0.86206,0.90611,0.94105,0.98454},
    {0.67153,-0.0408,0.42052,0.5287,0.45304,0.75413,1.10372,1.21209,1.20345,1.41037,1.54305,1.45275},
    {-0.89058,-0.19006,0.09939,0.3084,0.50143,0.69886,0.79809,0.84393,0.87415,0.91984,0.95064,0.98841},
    {0.43918,-0.3747,0.26458,0.39789,0.27932,0.65158,1.01058,1.06662,1.02238,1.29735,1.43525,1.29579}));

  return out;
}

static double SafeExp(double z) {
  return std::exp(std::clamp(z, -60.0, 60.0));
}

// Forward and backward production amplitudes are normalized to one at x=+1
// and x=-1, respectively.
static std::complex<double> ForwardAmp(double x, double slopeF) {
  return {SafeExp(0.5 * slopeF * (x - 1.0)), 0.0};
}
static std::complex<double> BackwardAmp(double x, double slopeB) {
  return {SafeExp(-0.5 * slopeB * (x + 1.0)), 0.0};
}

class Objective {
public:
  enum class Model { OneComponent, TwoComponent };

  Objective(const std::vector<DataSet>& data, Model model)
    : data_(data), model_(model) {}

  unsigned NPar() const { return model_ == Model::OneComponent ? 5u : 9u; }

  double operator()(const double* p) const {
    // One component:
    // p0 = forward slope; p1..p4 = log normalizations for A..D.
    //
    // Two components:
    // p0 = forward slope, p1 = backward slope,
    // p2 = log relative backward amplitude for Lambda(1405) pi,
    // p3 = phase for Lambda(1405) pi,
    // p4 = log relative backward amplitude for Sigma pi,
    // p5 = phase for Sigma pi,
    // p6..p9 would be four norms, but to keep 9 parameters we use p5..p8 norms
    // and fix the Sigma-pi phase to zero. Actual mapping below:
    // p0 slopeF, p1 slopeB, p2 logR_L, p3 phi_L, p4 logR_S,
    // p5..p8 log normalizations A..D.

    double chi2 = 0.0;
    for (size_t id = 0; id < data_.size(); ++id) {
      const auto& d = data_[id];
      const double norm = SafeExp(p[(model_ == Model::OneComponent ? 1 : 5) + id]);
      for (size_t i = 0; i < d.x.size(); ++i) {
        const double pred = norm * Shape(d.x[i], d.lambda1405Pi, p);
        const double pull = (d.y[i] - pred) / d.ey[i];
        chi2 += pull * pull;
      }
    }
    return chi2;
  }

  double Shape(double x, bool lambda1405Pi, const double* p) const {
    const auto f = ForwardAmp(x, p[0]);
    if (model_ == Model::OneComponent) return std::norm(f);

    const auto b = BackwardAmp(x, p[1]);
    const double logR = lambda1405Pi ? p[2] : p[4];
    const double phi  = lambda1405Pi ? p[3] : 0.0;
    const std::complex<double> phase = std::polar(1.0, phi);
    const auto amp = f + SafeExp(logR) * phase * b;
    return std::norm(amp);
  }

private:
  const std::vector<DataSet>& data_;
  Model model_;
};

struct FitResult {
  Objective::Model model;
  bool ok = false;
  double chi2 = 0.0;
  int ndf = 0;
  std::vector<double> par;
  std::vector<double> err;
};

static int CountPoints(const std::vector<DataSet>& data) {
  int n = 0;
  for (const auto& d : data) n += static_cast<int>(d.x.size());
  return n;
}

static FitResult Fit(const std::vector<DataSet>& data, Objective::Model model) {
  Objective obj(data, model);
  ROOT::Math::Functor fcn(obj, obj.NPar());
  std::unique_ptr<ROOT::Math::Minimizer> min(
    ROOT::Math::Factory::CreateMinimizer("Minuit2", "Migrad"));
  min->SetFunction(fcn);
  min->SetMaxFunctionCalls(300000);
  min->SetMaxIterations(30000);
  min->SetTolerance(1e-6);
  min->SetPrintLevel(1);

  if (model == Objective::Model::OneComponent) {
    min->SetLimitedVariable(0, "slopeF", 7.0, 0.05, 0.0, 30.0);
    for (int i = 0; i < 4; ++i)
      min->SetVariable(1+i, ("logN_" + data[i].key).c_str(), std::log(5.0), 0.05);
  } else {
    min->SetLimitedVariable(0, "slopeF", 7.0, 0.05, 0.0, 30.0);
    min->SetLimitedVariable(1, "slopeB", 7.0, 0.05, 0.0, 30.0);
    min->SetLimitedVariable(2, "logR_L1405pi", -3.0, 0.05, -10.0, 5.0);
    min->SetLimitedVariable(3, "phi_L1405pi", 0.0, 0.02, -TMath::Pi(), TMath::Pi());
    min->SetLimitedVariable(4, "logR_Sigmapi", 0.0, 0.05, -10.0, 5.0);
    for (int i = 0; i < 4; ++i)
      min->SetVariable(5+i, ("logN_" + data[i].key).c_str(), std::log(5.0), 0.05);
  }

  FitResult r;
  r.model = model;
  r.ok = min->Minimize();
  r.chi2 = min->MinValue();
  r.ndf = CountPoints(data) - static_cast<int>(obj.NPar());
  r.par.assign(min->X(), min->X() + obj.NPar());
  r.err.assign(min->Errors(), min->Errors() + obj.NPar());
  return r;
}

static double AIC(const FitResult& r) {
  const int k = static_cast<int>(r.par.size());
  return r.chi2 + 2.0 * k;
}
static double BIC(const FitResult& r, int n) {
  const int k = static_cast<int>(r.par.size());
  return r.chi2 + k * std::log(static_cast<double>(n));
}

static TGraphErrors* MakeGraph(const DataSet& d) {
  auto* g = new TGraphErrors(static_cast<int>(d.x.size()));
  g->SetName(("gr_" + d.key).c_str());
  for (size_t i = 0; i < d.x.size(); ++i) {
    g->SetPoint(i, d.x[i], d.y[i]);
    g->SetPointError(i, d.ex[i], d.ey[i]);
  }
  g->SetMarkerStyle(20);
  g->SetMarkerSize(0.9);
  g->SetLineWidth(1);
  return g;
}

static double Prediction(const DataSet& d, size_t id, double x,
                         const FitResult& fit) {
  const int normOffset = fit.model == Objective::Model::OneComponent ? 1 : 5;
  const double norm = SafeExp(fit.par.at(normOffset + id));

  const auto f = ForwardAmp(x, fit.par[0]);
  if (fit.model == Objective::Model::OneComponent) return norm * std::norm(f);

  const auto b = BackwardAmp(x, fit.par[1]);
  const double logR = d.lambda1405Pi ? fit.par[2] : fit.par[4];
  const double phi = d.lambda1405Pi ? fit.par[3] : 0.0;
  const auto amp = f + SafeExp(logR) * std::polar(1.0, phi) * b;
  return norm * std::norm(amp);
}

static void DrawFit(const std::vector<DataSet>& data,
                    const FitResult& fit,
                    const char* outPdf,
                    const char* canvasName) {
  auto* c = new TCanvas(canvasName, canvasName, 1050, 850);
  c->Divide(2,2);

  for (size_t id = 0; id < data.size(); ++id) {
    c->cd(static_cast<int>(id)+1);
    gPad->SetLogy();
    gPad->SetLeftMargin(0.14);
    gPad->SetBottomMargin(0.13);

    auto* frame = new TH1D(("frame_" + data[id].key + canvasName).c_str(),
                           (data[id].title + ";cos#theta^{*};Weighted events / 0.02").c_str(),
                           100, -1.0, 1.0);
    frame->SetMinimum(0.08);
    double ymax = 1.0;
    for (double y : data[id].y) ymax = std::max(ymax, y);
    frame->SetMaximum(3.0 * ymax);
    frame->Draw();

    auto* g = MakeGraph(data[id]);
    g->Draw("P SAME");

    const int ncurve = 500;
    auto* curve = new TGraphErrors(ncurve);
    curve->SetName(("fit_" + data[id].key + canvasName).c_str());
    curve->SetLineWidth(2);
    for (int i = 0; i < ncurve; ++i) {
      const double x = -1.0 + 2.0 * i / (ncurve - 1.0);
      curve->SetPoint(i, x, Prediction(data[id], id, x, fit));
    }
    curve->Draw("L SAME");

    TLatex tx;
    tx.SetNDC();
    tx.SetTextSize(0.040);
    tx.DrawLatex(0.17, 0.84,
      fit.model == Objective::Model::OneComponent ? "one common component" : "two coherent components");
  }
  c->SaveAs(outPdf);
}

static void WriteSummary(const std::vector<DataSet>& data,
                         const FitResult& h0,
                         const FitResult& h1,
                         const KamanoConstraint& k) {
  std::ofstream out("sigma1670_fit_summary.txt");
  const int n = CountPoints(data);
  out << std::fixed << std::setprecision(6);
  out << "Kamano Model-A D13 information\n";
  out << "pole mass [MeV]       = " << k.poleMassMeV << " +/- " << k.poleMassErrMeV << "\n";
  out << "-Im pole [MeV]        = " << k.halfWidthMeV << " +/- " << k.halfWidthErrMeV << "\n";
  out << "total width [MeV]     = " << k.totalWidthMeV() << "\n";
  out << "B(Sigma pi)           = " << k.brSigmaPi << "\n";
  out << "R(piSigma,KbarN) [MeV]= " << k.residueSigmaPiMagMeV
      << " phase " << k.residueSigmaPiPhaseDeg << " deg\n";
  out << "NOTE: pi Sigma* in Kamano means pi Sigma(1385), not pi Lambda(1405).\n\n";

  auto dump = [&](const char* name, const FitResult& r) {
    out << name << "\n";
    out << "success = " << r.ok << "\n";
    out << "chi2/ndf = " << r.chi2 << " / " << r.ndf
        << " = " << (r.ndf > 0 ? r.chi2/r.ndf : 0.0) << "\n";
    out << "AIC = " << AIC(r) << "\n";
    out << "BIC = " << BIC(r,n) << "\n";
    for (size_t i = 0; i < r.par.size(); ++i)
      out << "p[" << i << "] = " << r.par[i] << " +/- " << r.err[i] << "\n";
    out << "\n";
  };
  dump("H0: one common production component", h0);
  dump("H1: two coherent production components", h1);
  out << "Delta chi2 (H0-H1) = " << h0.chi2-h1.chi2 << "\n";
  out << "Delta AIC  (H0-H1) = " << AIC(h0)-AIC(h1) << "\n";
  out << "Delta BIC  (H0-H1) = " << BIC(h0,n)-BIC(h1,n) << "\n";
  out << "Interpretation: H1 is a test for an additional production amplitude, not by itself proof of a second pole.\n";
}

} // namespace Sigma1670Fit

void sigma1670_kamano_fit() {
  using namespace Sigma1670Fit;
  gStyle->SetOptStat(0);
  gStyle->SetOptFit(0);

  const auto data = LoadTimmermansData();
  const KamanoConstraint kamano;

  std::cout << "Loaded " << CountPoints(data) << " angular-distribution points.\n";
  std::cout << "Kamano Model-A constraint: M_pole=" << kamano.poleMassMeV
            << " MeV, Gamma=" << kamano.totalWidthMeV()
            << " MeV, B(Sigma pi)=" << kamano.brSigmaPi << "\n";
  std::cout << "WARNING: Kamano piSigma* is piSigma(1385), not piLambda(1405).\n";

  const FitResult h0 = Fit(data, Objective::Model::OneComponent);
  const FitResult h1 = Fit(data, Objective::Model::TwoComponent);

  DrawFit(data, h0, "sigma1670_one_component.pdf", "c_one");
  DrawFit(data, h1, "sigma1670_two_component.pdf", "c_two");
  WriteSummary(data, h0, h1, kamano);

  TFile fout("sigma1670_fit_results.root", "RECREATE");
  for (const auto& d : data) {
    auto* g = MakeGraph(d);
    g->Write();
  }
  fout.Close();

  const int n = CountPoints(data);
  std::cout << "\nH0 chi2/ndf = " << h0.chi2 << "/" << h0.ndf << "\n";
  std::cout << "H1 chi2/ndf = " << h1.chi2 << "/" << h1.ndf << "\n";
  std::cout << "Delta chi2 = " << h0.chi2-h1.chi2 << "\n";
  std::cout << "Delta AIC  = " << AIC(h0)-AIC(h1) << "\n";
  std::cout << "Delta BIC  = " << BIC(h0,n)-BIC(h1,n) << "\n";
  std::cout << "Wrote PDFs, ROOT file, and sigma1670_fit_summary.txt\n";
}
