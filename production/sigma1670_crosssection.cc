#include <Math/Factory.h>
#include <Math/Functor.h>
#include <Math/Minimizer.h>

#include <TCanvas.h>
#include <TFile.h>
#include <TF1.h>
#include <TGraphErrors.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TStyle.h>
#include <TSystem.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kMaxOrder = 3;
constexpr int kNData = 4;
constexpr const char *kOutputPdf = "sigma1670_crosssection_multipdf.pdf";
constexpr const char *kDataFile = "Sigma1670PlusPiMinus.root";

struct DataSet {
  const char *key;
  double yMax;
};

double P(int order, double x) {
  if (order == 0) return 1.0;
  if (order == 1) return x;
  double pnm2 = 1.0;
  double pnm1 = x;
  for (int n = 2; n <= order; ++n) {
    const double pn = ((2.0*n - 1.0)*x*pnm1 - (n - 1.0)*pnm2) / n;
    pnm2 = pnm1;
    pnm1 = pn;
  }
  return pnm1;
}

double Legendre0(double *x, double *a) { return a[0]*P(0, x[0]); }
double Legendre1(double *x, double *a) { return Legendre0(x,a) + a[1]*P(1,x[0]); }
double Legendre2(double *x, double *a) { return Legendre1(x,a) + a[2]*P(2,x[0]); }
double Legendre3(double *x, double *a) { return Legendre2(x,a) + a[3]*P(3,x[0]); }

using FitFunction = double (*)(double *, double *);
const FitFunction kFitFunctions[] = {Legendre0, Legendre1, Legendre2, Legendre3};

TString FindDataFile() {
  const TString candidates[] = {Form("data/%s", kDataFile),
                                Form("../data/%s", kDataFile)};
  for (const auto &path : candidates)
    if (!gSystem->AccessPathName(path)) return path;
  throw std::runtime_error(Form("cannot find data/%s", kDataFile));
}

void StyleGraph(TGraphErrors &graph, double yMax) {
  graph.SetMarkerStyle(20);
  graph.SetMarkerSize(0.75);
  graph.SetMarkerColor(kBlue + 1);
  graph.SetLineColor(kBlue + 1);
  graph.GetXaxis()->SetLimits(-1.0, 1.0);
  graph.SetMinimum(0.0);
  graph.SetMaximum(yMax);
  graph.GetXaxis()->CenterTitle();
  graph.GetYaxis()->CenterTitle();
}

TF1 *MakeLegendre(const TString &name, int order) {
  auto *fit = new TF1(name, kFitFunctions[order], -1.0, 1.0, order + 1);
  const char *names[] = {"a_{0}", "a_{1}", "a_{2}", "a_{3}"};
  for (int l = 0; l <= order; ++l) fit->SetParName(l, names[l]);
  fit->SetLineColor(kRed + 1);
  fit->SetLineWidth(2);
  return fit;
}

void DrawIndividualOrderScan(const DataSet &data, const TGraphErrors &source,
                             TCanvas &canvas) {
  canvas.Clear();
  std::cout << "\nIndividual fits, dataset " << data.key << std::endl;

  auto *graph = static_cast<TGraphErrors *>(
    source.Clone(Form("individual_%s", data.key)));
  graph->SetTitle(Form("Dataset %s: Legendre-order comparison;cos#theta;Weighted Events / 0.02",
                       data.key));
  StyleGraph(*graph, data.yMax);
  graph->Draw("AP");

  auto *legend = new TLegend(0.13, 0.61, 0.48, 0.88);
  legend->SetBorderSize(0);
  legend->SetFillStyle(0);
  legend->AddEntry(graph, "data", "pe");
  const int colors[] = {kGray + 2, kGreen + 2, kOrange + 7, kRed + 1};
  const int styles[] = {2, 7, 9, 1};

  for (int order = 0; order <= kMaxOrder; ++order) {
    auto *fit = MakeLegendre(Form("fit_%s_P%d", data.key, order), order);
    fit->SetLineColor(colors[order]);
    fit->SetLineStyle(styles[order]);
    graph->Fit(fit, "RQEX0N");
    fit->Draw("SAME");
    legend->AddEntry(fit, Form("P_{0}...P_{%d}  (#chi^{2}/ndf=%.1f/%d)",
                               order, fit->GetChisquare(), fit->GetNDF()), "l");
    std::cout << "  through a" << order << ": chi2/ndf = "
              << fit->GetChisquare() << "/" << fit->GetNDF();
    for (int l = 0; l <= order; ++l)
      std::cout << "  a" << l << "=" << fit->GetParameter(l);
    std::cout << std::endl;
  }
  legend->Draw();
  canvas.Modified();
  canvas.Update();
}

// Simultaneous-fit hypothesis:
//   y_i(x) = N_i [P0(x) + r1 P1(x) + ... + rL PL(x)].
// Each final state i has its own positive normalization N_i, while the
// dimensionless shape ratios r_l = a_l/a_0 are common to all channels.
class SimultaneousChi2 {
public:
  SimultaneousChi2(const std::vector<TGraphErrors *> &graphs, int order)
    : graphs_(graphs), order_(order) {}

  unsigned NPar() const { return kNData + order_; }

  double operator()(const double *par) const {
    double chi2 = 0.0;
    for (int id = 0; id < kNData; ++id) {
      const double norm = std::exp(par[id]);
      for (int ip = 0; ip < graphs_[id]->GetN(); ++ip) {
        double x = 0.0, y = 0.0;
        graphs_[id]->GetPoint(ip, x, y);
        double shape = 1.0;
        for (int l = 1; l <= order_; ++l)
          shape += par[kNData + l - 1] * P(l, x);
        const double ey = graphs_[id]->GetErrorY(ip);
        if (ey > 0.0) {
          const double pull = (y - norm*shape) / ey;
          chi2 += pull*pull;
        }
      }
    }
    return chi2;
  }

private:
  const std::vector<TGraphErrors *> &graphs_;
  int order_;
};

struct SimultaneousResult {
  bool ok = false;
  double chi2 = 0.0;
  int ndf = 0;
  std::vector<double> norm;
  std::vector<double> ratio;
};

SimultaneousResult FitSimultaneously(const std::vector<TGraphErrors *> &graphs,
                                    int order) {
  SimultaneousChi2 objective(graphs, order);
  ROOT::Math::Functor function(objective, objective.NPar());
  std::unique_ptr<ROOT::Math::Minimizer> minimizer(
    ROOT::Math::Factory::CreateMinimizer("Minuit2", "Migrad"));
  minimizer->SetFunction(function);
  minimizer->SetMaxFunctionCalls(100000);
  minimizer->SetTolerance(1e-7);
  minimizer->SetPrintLevel(0);

  for (int id = 0; id < kNData; ++id) {
    double sum = 0.0;
    for (int ip = 0; ip < graphs[id]->GetN(); ++ip) {
      double x = 0.0, y = 0.0;
      graphs[id]->GetPoint(ip, x, y);
      sum += std::max(y, 1e-6);
    }
    const double mean = sum / graphs[id]->GetN();
    minimizer->SetLimitedVariable(id, Form("logN_%d", id), std::log(mean),
                                  0.02, -20.0, 20.0);
  }
  for (int l = 1; l <= order; ++l)
    minimizer->SetLimitedVariable(kNData + l - 1, Form("r%d", l),
                                  0.0, 0.02, -20.0, 20.0);

  SimultaneousResult result;
  result.ok = minimizer->Minimize();
  result.chi2 = minimizer->MinValue();
  int nPoints = 0;
  for (const auto *graph : graphs) nPoints += graph->GetN();
  result.ndf = nPoints - static_cast<int>(objective.NPar());
  const double *p = minimizer->X();
  for (int id = 0; id < kNData; ++id) result.norm.push_back(std::exp(p[id]));
  for (int l = 1; l <= order; ++l) result.ratio.push_back(p[kNData + l - 1]);
  return result;
}

void DrawSimultaneousOrderScan(
    const DataSet *data, const std::vector<TGraphErrors *> &graphs,
    const std::vector<SimultaneousResult> &results, TCanvas &canvas) {
  canvas.Clear();
  canvas.Divide(2, 2);
  const int colors[] = {kGray + 2, kGreen + 2, kOrange + 7, kRed + 1};
  const int styles[] = {2, 7, 9, 1};

  for (int id = 0; id < kNData; ++id) {
    canvas.cd(id + 1);
    auto *graph = static_cast<TGraphErrors *>(
      graphs[id]->Clone(Form("simultaneous_%s", data[id].key)));
    graph->SetTitle(Form("Dataset %s: simultaneous-order comparison;cos#theta;Weighted Events / 0.02",
                         data[id].key));
    StyleGraph(*graph, data[id].yMax);
    graph->Draw("AP");

    auto *legend = new TLegend(0.12, 0.62, 0.60, 0.89);
    legend->SetBorderSize(0);
    legend->SetFillStyle(0);
    legend->SetTextSize(0.032);
    legend->AddEntry(graph, "data", "pe");
    for (int order = 0; order <= kMaxOrder; ++order) {
      const auto &result = results[order];
      auto *curve = MakeLegendre(Form("global_%s_P%d", data[id].key, order), order);
      curve->SetLineColor(colors[order]);
      curve->SetLineStyle(styles[order]);
      curve->SetParameter(0, result.norm[id]);
      for (int l = 1; l <= order; ++l)
        curve->SetParameter(l, result.norm[id] * result.ratio[l - 1]);
      curve->Draw("SAME");
      legend->AddEntry(curve, Form("P_{0}...P_{%d}  (global #chi^{2}/ndf=%.1f/%d)",
                                   order, result.chi2, result.ndf), "l");
    }
    legend->Draw();
  }
  canvas.Modified();
  canvas.Update();
}

} // namespace

void sigma1670_crosssection() {
  gStyle->SetOptStat(0);
  gStyle->SetOptFit(1111);
  gStyle->SetNdivisions(105, "XY");

  const DataSet data[] = {{"A",70.0}, {"B",55.0}, {"C",70.0}, {"D",45.0}};
  const TString dataPath = FindDataFile();
  std::unique_ptr<TFile> input(TFile::Open(dataPath, "READ"));
  if (!input || input->IsZombie())
    throw std::runtime_error(Form("cannot open %s", dataPath.Data()));

  std::vector<TGraphErrors *> graphs;
  for (const auto &set : data) {
    auto *graph = dynamic_cast<TGraphErrors *>(
      input->Get(Form("crosssection_%s", set.key)));
    if (!graph) throw std::runtime_error(Form("missing crosssection_%s", set.key));
    graphs.push_back(graph);
  }

  TCanvas canvas("sigma1670_canvas", "Sigma(1670) Legendre fits", 1000, 800);
  canvas.Print(Form("%s[", kOutputPdf));

  // Four pages: one order scan for each measured final state.
  for (int id = 0; id < kNData; ++id) {
    DrawIndividualOrderScan(data[id], *graphs[id], canvas);
    canvas.Print(kOutputPdf);
  }

  // One page: overlay all simultaneous common-shape orders in each channel.
  std::cout << "\nSimultaneous fits (independent N_i, shared a_l/a_0)" << std::endl;
  std::vector<SimultaneousResult> simultaneousResults;
  for (int order = 0; order <= kMaxOrder; ++order) {
    const auto result = FitSimultaneously(graphs, order);
    simultaneousResults.push_back(result);
    std::cout << "  through a" << order << ": status="
              << (result.ok ? "OK" : "FAILED") << "  chi2/ndf="
              << result.chi2 << "/" << result.ndf;
    for (int l = 1; l <= order; ++l)
      std::cout << "  a" << l << "/a0=" << result.ratio[l - 1];
    std::cout << std::endl;
  }
  DrawSimultaneousOrderScan(data, graphs, simultaneousResults, canvas);
  canvas.Print(kOutputPdf);

  canvas.Print(Form("%s]", kOutputPdf));
  std::cout << "Wrote five-page PDF: " << kOutputPdf << std::endl;
}
