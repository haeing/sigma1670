#include <TCanvas.h>
#include <TFile.h>
#include <TF1.h>
#include <TGraphErrors.h>
#include <TMath.h>
#include <TStyle.h>
#include <TSystem.h>

#include <iostream>
#include <memory>
#include <stdexcept>

namespace {

// Use the same small number of moments for both Sigma(1670) decay modes.
// P0,...,P3 gives enough flexibility for the forward/backward structures
// without using the high-order (up to P12) fits from the old macro.
constexpr int kLegendreOrder = 3;
constexpr const char *kOutputPdf = "sigma1670_crosssection_multipdf.pdf";
constexpr const char *kDataFile = "Sigma1670PlusPiMinus.root";

double LegendreFit(double *x, double *par) {
  const double z = x[0];
  double value = par[0];                         // P0(z)
  if (kLegendreOrder == 0) return value;

  double pnm2 = 1.0;
  double pnm1 = z;
  value += par[1] * pnm1;                       // P1(z)
  for (int n = 2; n <= kLegendreOrder; ++n) {
    const double pn = ((2.0*n - 1.0)*z*pnm1 - (n - 1.0)*pnm2) / n;
    value += par[n] * pn;
    pnm2 = pnm1;
    pnm1 = pn;
  }
  return value;
}

struct DataSet {
  const char *key;
  double yMax;
};

TString FindDataFile() {
  const TString candidates[] = {
    Form("data/%s", kDataFile),
    Form("../data/%s", kDataFile)
  };
  for (const auto &path : candidates)
    if (!gSystem->AccessPathName(path)) return path;

  throw std::runtime_error(Form("cannot find data/%s", kDataFile));
}

void DrawAndFit(const DataSet &data, TGraphErrors &graph, TCanvas &canvas) {
  auto *fit = new TF1(Form("legendre_%s", data.key), LegendreFit,
                      -1.0, 1.0, kLegendreOrder + 1);
  fit->SetParNames("a_{0}", "a_{1}", "a_{2}", "a_{3}");
  fit->SetLineColor(kRed + 1);
  fit->SetLineWidth(2);

  canvas.Clear();
  graph.SetMarkerStyle(20);
  graph.SetMarkerColor(kBlue + 1);
  graph.SetLineColor(kBlue + 1);
  graph.Draw("AP");
  graph.GetXaxis()->SetLimits(-1.0, 1.0);
  graph.SetMinimum(0.0);
  graph.SetMaximum(data.yMax);
  graph.GetXaxis()->CenterTitle();
  graph.GetYaxis()->CenterTitle();

  // Linear in the Legendre coefficients, so no initial parameter tuning is
  // required. EX0 keeps the horizontal bin widths on the plot but excludes
  // them from the chi-square; only the measured yield errors weight the fit.
  graph.Fit(fit, "REX0");
  canvas.Modified();
  canvas.Update();

  std::cout << "Dataset " << data.key << ": " << graph.GetTitle()
            << ": chi2/ndf = " << fit->GetChisquare() << "/"
            << fit->GetNDF() << "\n  coefficients:";
  for (int l = 0; l <= kLegendreOrder; ++l)
    std::cout << "  a" << l << "=" << fit->GetParameter(l);
  std::cout << std::endl;
}

} // namespace

void sigma1670_crosssection() {
  gStyle->SetOptStat(0);
  gStyle->SetOptFit(1111);
  gStyle->SetNdivisions(105, "XY");

  const DataSet data[] = {
    {"A", 70.0},
    {"B", 55.0},
    {"C", 70.0},
    {"D", 45.0}
  };

  const TString dataPath = FindDataFile();
  std::unique_ptr<TFile> input(TFile::Open(dataPath, "READ"));
  if (!input || input->IsZombie())
    throw std::runtime_error(Form("cannot open %s", dataPath.Data()));

  TCanvas canvas("sigma1670_canvas", "Sigma(1670) Legendre fits", 700, 650);
  canvas.Print(Form("%s[", kOutputPdf));
  for (const auto &set : data) {
    const TString graphName = Form("crosssection_%s", set.key);
    auto *graph = dynamic_cast<TGraphErrors *>(input->Get(graphName));
    if (!graph)
      throw std::runtime_error(Form("missing TGraphErrors: %s", graphName.Data()));
    DrawAndFit(set, *graph, canvas);
    canvas.Print(kOutputPdf);
  }
  canvas.Print(Form("%s]", kOutputPdf));

  std::cout << "Wrote four-page PDF: " << kOutputPdf << std::endl;
}
