// Simultaneous Legendre-order analysis of Timmermans production-angle data.
// Run from production/:
//   root -l -b -q -e '.L production-fit.cc+' -e 'production_fit();'

#include <Math/Factory.h>
#include <Math/Functor.h>
#include <Math/Minimizer.h>
#include <TCanvas.h>
#include <TDatime.h>
#include <TFile.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TLegend.h>
#include <TMath.h>
#include <TNamed.h>
#include <TParameter.h>
#include <TPaveText.h>
#include <TString.h>
#include <TStyle.h>
#include <TSystem.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ProductionLegendre {

constexpr int kNData=4;
constexpr int kMaxOrder=3;
constexpr const char *kDataFile="Sigma1670PlusPiMinus.root";
constexpr const char *kOutputPdf="production-fit.pdf";
constexpr const char *kOutputRoot="production-fit.root";

enum DecayMode { Lambda1405Pi=0, SigmaPi=1 };
enum class Sharing { AllChannels, ByDecayMode };

struct DataSet {
  const char *key;
  const char *label;
  DecayMode mode;
  std::unique_ptr<TGraphErrors> graph;
};

struct FormationInput {
  bool loaded=false;
  TString source="not found";
  double mass=1.67660, massError=0.00231;
  double width=0.05221, widthError=0.00549;
};

struct FitResult {
  Sharing sharing=Sharing::AllChannels;
  int order=0;
  bool ok=false;
  int status=-1;
  double chi2=std::numeric_limits<double>::infinity();
  int ndf=0;
  std::vector<double> parameter;
  std::vector<double> error;
};

const char *SharingName(Sharing sharing) {
  return sharing==Sharing::AllChannels
    ? "S0: single Sigma(1670), strict factorization"
    : "S1: single Sigma(1670), effective decay responses";
}

double GoodnessPValue(const FitResult &fit) {
  return fit.ndf>0?TMath::Prob(fit.chi2,fit.ndf):0.0;
}

double NestedPValue(const FitResult &strict,const FitResult &response) {
  const int extra=int(response.parameter.size()-strict.parameter.size());
  return extra>0?TMath::Prob(strict.chi2-response.chi2,extra):1.0;
}

TString FindFile(const std::vector<TString> &paths) {
  for(const auto &path:paths) if(!gSystem->AccessPathName(path)) return path;
  return "";
}

FormationInput LoadFormationInput() {
  FormationInput result;
  const TString path=FindFile({"../formation/Formation_Amplitude_Fit.root",
                               "formation/Formation_Amplitude_Fit.root"});
  if(path.IsNull()) return result;
  TFile input(path,"READ"); if(input.IsZombie()) return result;
  auto read=[&](const char *name,double fallback) {
    auto *value=dynamic_cast<TParameter<double>*>(input.Get(name));
    return value?value->GetVal():fallback;
  };
  result.mass=read("M",result.mass); result.massError=read("M_error",result.massError);
  result.width=read("Gamma",result.width); result.widthError=read("Gamma_error",result.widthError);
  result.loaded=true; result.source=path; return result;
}

std::vector<DataSet> LoadData() {
  const TString path=FindFile({Form("../data/%s",kDataFile),Form("data/%s",kDataFile)});
  if(path.IsNull()) throw std::runtime_error("cannot find production ROOT data");
  TFile input(path,"READ");
  struct Def { const char *key; const char *label; DecayMode mode; };
  const Def definitions[kNData]={
    {"A","#Lambda(1405)#pi: #Sigma^{+}#pi^{-}#pi^{+}#pi^{-}",Lambda1405Pi},
    {"B","#Sigma#pi: #Sigma^{0}#pi^{+}#pi^{-}",SigmaPi},
    {"C","#Lambda(1405)#pi: #Sigma^{-}#pi^{+}#pi^{+}#pi^{-}",Lambda1405Pi},
    {"D","#Sigma#pi: #Sigma^{+}#pi^{0}#pi^{-}",SigmaPi}
  };
  std::vector<DataSet> data;
  for(const auto &definition:definitions) {
    auto *source=dynamic_cast<TGraphErrors*>(input.Get(Form("crosssection_%s",definition.key)));
    if(!source) throw std::runtime_error(Form("missing crosssection_%s",definition.key));
    DataSet set{definition.key,definition.label,definition.mode,nullptr};
    set.graph.reset(static_cast<TGraphErrors*>(source->Clone(Form("data_%s",definition.key))));
    data.push_back(std::move(set));
  }
  return data;
}

double Legendre(int order,double x) {
  if(order==0) return 1.0;
  if(order==1) return x;
  double previous2=1.0,previous1=x;
  for(int n=2;n<=order;++n) {
    const double current=((2.0*n-1.0)*x*previous1-(n-1.0)*previous2)/n;
    previous2=previous1; previous1=current;
  }
  return previous1;
}

int NParameters(Sharing sharing,int order) {
  return kNData+(sharing==Sharing::AllChannels?order:2*order);
}

int RatioIndex(Sharing sharing,int order,DecayMode mode,int ell) {
  if(sharing==Sharing::AllChannels) return kNData+ell-1;
  return kNData+static_cast<int>(mode)*order+ell-1;
}

TString ParameterName(Sharing sharing,int order,int id) {
  if(id<kNData) return Form("logN_%c",'A'+id);
  if(sharing==Sharing::AllChannels) return Form("r%d_common",id-kNData+1);
  const int relative=id-kNData;
  const int mode=relative/order,ell=relative%order+1;
  return Form("r%d_%s",ell,mode==Lambda1405Pi?"Lambda1405Pi":"SigmaPi");
}

double Shape(double x,DecayMode mode,const FitResult &fit) {
  double shape=1.0;
  for(int ell=1;ell<=fit.order;++ell)
    shape+=fit.parameter[RatioIndex(fit.sharing,fit.order,mode,ell)]*Legendre(ell,x);
  return shape;
}

double Prediction(const DataSet &set,int id,double x,const FitResult &fit) {
  return std::exp(fit.parameter[id])*Shape(x,set.mode,fit);
}

class Objective {
public:
  Objective(const std::vector<DataSet> &data,Sharing sharing,int order)
    : data_(data),sharing_(sharing),order_(order) {}
  double operator()(const double *p) const {
    double chi2=0.0;
    for(int id=0;id<kNData;++id) {
      const auto &graph=*data_[id].graph;
      for(int point=0;point<graph.GetN();++point) {
        double x=0.0,y=0.0; graph.GetPoint(point,x,y);
        const double ey=graph.GetErrorY(point); if(!(ey>0.0)) continue;
        double shape=1.0;
        for(int ell=1;ell<=order_;++ell)
          shape+=p[RatioIndex(sharing_,order_,data_[id].mode,ell)]*Legendre(ell,x);
        const double pull=(y-std::exp(p[id])*shape)/ey; chi2+=pull*pull;
      }
    }
    return chi2;
  }
private:
  const std::vector<DataSet> &data_; Sharing sharing_; int order_;
};

int CountPoints(const std::vector<DataSet> &data) {
  int n=0; for(const auto &set:data) n+=set.graph->GetN(); return n;
}

FitResult Fit(const std::vector<DataSet> &data,Sharing sharing,int order,int starts) {
  Objective objective(data,sharing,order);
  ROOT::Math::Functor function(objective,NParameters(sharing,order));
  FitResult best; best.sharing=sharing; best.order=order;
  std::mt19937 engine(1670+100*order+(sharing==Sharing::AllChannels?0:1405));
  std::uniform_real_distribution<double> randomRatio(-1.0,1.0);
  for(int start=0;start<std::max(1,starts);++start) {
    auto min=std::unique_ptr<ROOT::Math::Minimizer>(ROOT::Math::Factory::CreateMinimizer("Minuit2","Migrad"));
    min->SetFunction(function); min->SetMaxFunctionCalls(100000);
    min->SetTolerance(1.0e-7); min->SetPrintLevel(0);
    for(int id=0;id<kNData;++id) {
      double mean=0.0;
      for(int point=0;point<data[id].graph->GetN();++point) {
        double x=0.0,y=0.0; data[id].graph->GetPoint(point,x,y); mean+=std::max(y,1.0e-6);
      }
      mean/=data[id].graph->GetN();
      min->SetLimitedVariable(id,ParameterName(sharing,order,id).Data(),std::log(mean),0.03,-20.0,20.0);
    }
    for(int id=kNData;id<NParameters(sharing,order);++id)
      min->SetLimitedVariable(id,ParameterName(sharing,order,id).Data(),
        start==0?0.0:randomRatio(engine),0.02,-20.0,20.0);
    const bool ok=min->Minimize();
    if(!std::isfinite(min->MinValue()) || min->MinValue()>=best.chi2) continue;
    best.ok=ok; best.status=min->Status(); best.chi2=min->MinValue();
    best.ndf=CountPoints(data)-NParameters(sharing,order);
    best.parameter.assign(min->X(),min->X()+NParameters(sharing,order));
    best.error.assign(min->Errors(),min->Errors()+NParameters(sharing,order));
  }
  return best;
}

double AIC(const FitResult &fit) { return fit.chi2+2.0*fit.parameter.size(); }
double BIC(const FitResult &fit,int n) { return fit.chi2+fit.parameter.size()*std::log(double(n)); }

double DataSetChi2(const std::vector<DataSet> &data,int id,const FitResult &fit) {
  double chi2=0.0; const auto &graph=*data[id].graph;
  for(int point=0;point<graph.GetN();++point) {
    double x=0.0,y=0.0; graph.GetPoint(point,x,y);
    const double ey=graph.GetErrorY(point); if(!(ey>0.0)) continue;
    const double pull=(y-Prediction(data[id],id,x,fit))/ey; chi2+=pull*pull;
  }
  return chi2;
}

std::unique_ptr<TGraph> ModelGraph(const DataSet &set,int id,const FitResult &fit,const char *name) {
  auto graph=std::make_unique<TGraph>(401); graph->SetName(name);
  for(int i=0;i<401;++i) { const double x=-1.0+2.0*i/400.0; graph->SetPoint(i,x,Prediction(set,id,x,fit)); }
  return graph;
}

void DrawCover(TCanvas &canvas,const std::vector<DataSet> &data,const FormationInput &formation,
               const std::vector<FitResult> &common,const std::vector<FitResult> &mode,int starts) {
  canvas.Clear(); TPaveText text(0.06,0.05,0.94,0.95,"NDC");
  text.SetBorderSize(0); text.SetFillColor(kWhite); text.SetTextAlign(12); text.SetTextFont(42); text.SetTextSize(0.026);
  TDatime now; text.AddText("Timmermans #Sigma(1670) production-angle Legendre fit");
  text.AddText(Form("Generated: %s; data: 4.2 GeV/c, %d points",now.AsSQLString(),CountPoints(data)));
  text.AddText("Angle: target-proton direction versus #Sigma(1670) direction in the overall CM");
  text.AddText(Form("Formation D13 metadata: M=%.6f #pm %.6f, #Gamma=%.6f #pm %.6f GeV",
    formation.mass,formation.massError,formation.width,formation.widthError));
  text.AddText("S0: one #Sigma(1670), factorized decay, common normalized production shape");
  text.AddText("S1: same one #Sigma(1670), effective P-wave/D-wave decay-response shapes");
  text.AddText("Fit: N_{i}[P_{0}+#Sigma r_{l}P_{l}(cos#theta_{p})], independent N_{i}");
  text.AddText(Form("Multi-starts per order/sharing model: %d",starts));
  for(int order=0;order<=kMaxOrder;++order)
    text.AddText(Form("P0...P%d: S0 %.2f/%d; S1 %.2f/%d; #Delta#chi^{2}=%.2f (%d dof), p=%.2g",
      order,common[order].chi2,common[order].ndf,mode[order].chi2,mode[order].ndf,
      common[order].chi2-mode[order].chi2,order,
      NestedPValue(common[order],mode[order])));
  text.AddText("M and #Gamma are not fitted: the production graphs have no invariant-mass axis.");
  text.Draw(); canvas.Modified(); canvas.Update();
}

void DrawOrderComparison(TCanvas &canvas,const std::vector<DataSet> &data,
                         const std::vector<FitResult> &fits,Sharing sharing) {
  canvas.Clear(); canvas.Divide(2,2);
  const int colors[]={kGray+2,kGreen+2,kOrange+7,kRed+1};
  const int styles[]={2,7,9,1};
  for(int id=0;id<kNData;++id) {
    canvas.cd(id+1); gPad->SetTopMargin(0.10);
    auto *display=static_cast<TGraphErrors*>(data[id].graph->Clone(Form("display_%s_%d",data[id].key,int(sharing))));
    display->SetTitle(Form("%s (%s);cos#theta_{p};Weighted events / 0.02",data[id].key,data[id].label));
    display->SetMarkerStyle(20); display->SetMarkerSize(0.75); display->SetMinimum(0.0); display->Draw("AP");
    auto *legend=new TLegend(0.12,0.59,0.63,0.89); legend->SetBorderSize(0); legend->SetFillStyle(0); legend->SetTextSize(0.030);
    legend->AddEntry(display,"data","pe");
    for(int order=0;order<=kMaxOrder;++order) {
      auto curve=ModelGraph(data[id],id,fits[order],Form("curve_%d_%s_P%d",int(sharing),data[id].key,order));
      curve->SetLineColor(colors[order]); curve->SetLineStyle(styles[order]); curve->SetLineWidth(2); curve->Draw("L SAME");
      legend->AddEntry(curve.release(),Form("P_{0}...P_{%d}: global #chi^{2}/ndf %.1f/%d",order,fits[order].chi2,fits[order].ndf),"l");
    }
    legend->Draw();
  }
}

void WriteRoot(const std::vector<DataSet> &data,const FormationInput &formation,
               const std::vector<FitResult> &common,const std::vector<FitResult> &mode) {
  TFile output(kOutputRoot,"RECREATE");
  TNamed("model","simultaneous differential-yield Legendre expansion").Write();
  TNamed("S0_interpretation",
    "one known Sigma(1670), strict production-decay factorization: common normalized shape").Write();
  TNamed("S1_interpretation",
    "one known Sigma(1670) retained, with unconstrained effective decay-mode response coefficients").Write();
  TNamed("identifiability_warning",
    "one-dimensional mass-integrated angular data cannot distinguish decay response from an additional resonance").Write();
  TNamed("formation_source",formation.source.Data()).Write();
  TParameter<double>("M_1670_formation",formation.mass).Write();
  TParameter<double>("Gamma_1670_formation",formation.width).Write();
  for(const auto *collection:{&common,&mode}) for(const auto &fit:*collection) {
    const TString directoryName=Form("%s_P%d",fit.sharing==Sharing::AllChannels?"Common":"DecayMode",fit.order);
    auto *directory=output.mkdir(directoryName); directory->cd();
    TParameter<double>("chi2",fit.chi2).Write(); TParameter<int>("ndf",fit.ndf).Write();
    TParameter<double>("goodness_p_value",GoodnessPValue(fit)).Write();
    TParameter<double>("AIC",AIC(fit)).Write(); TParameter<double>("BIC",BIC(fit,CountPoints(data))).Write();
    for(size_t i=0;i<fit.parameter.size();++i) {
      const TString name=ParameterName(fit.sharing,fit.order,int(i));
      TParameter<double>(name,fit.parameter[i]).Write(); TParameter<double>(name+"_error",fit.error[i]).Write();
    }
    for(int id=0;id<kNData;++id) {
      data[id].graph->Write(Form("data_%s",data[id].key));
      auto curve=ModelGraph(data[id],id,fit,Form("model_%s",data[id].key)); curve->Write();
    }
    output.cd();
  }
  output.Close();
}

void WriteSummary(const std::vector<DataSet> &data,const FormationInput &formation,
                  const std::vector<FitResult> &common,const std::vector<FitResult> &mode,int starts) {
  std::ofstream out("production-fit-summary.md");
  out << "# Production Legendre fit result\n\n- Formation source: `" << formation.source << "`\n"
      << "- Formation M/Gamma [GeV]: " << formation.mass << " / " << formation.width << "\n"
      << "- Points: " << CountPoints(data) << "\n- Starts per fit: " << starts << "\n\n"
      << "## Single-resonance sufficiency tests\n\n"
      << "- S0: one known Sigma(1670), strict production-decay factorization and one common normalized shape.\n"
      << "- S1: the same one Sigma(1670), with effective decay-mode response coefficients for Lambda(1405) pi and Sigma pi.\n\n"
      << "| Model | Order | chi-square | ndf | goodness p | AIC | BIC |\n|---|---:|---:|---:|---:|---:|---:|\n";
  for(const auto *fits:{&common,&mode}) for(const auto &fit:*fits)
    out << "| " << SharingName(fit.sharing) << " | " << fit.order << " | " << fit.chi2 << " | " << fit.ndf
        << " | " << GoodnessPValue(fit) << " | " << AIC(fit) << " | " << BIC(fit,CountPoints(data)) << " |\n";
  out << "\n## Nested S0 versus S1 test\n\n"
      << "| Order | Delta chi-square | Extra response parameters | asymptotic p |\n|---:|---:|---:|---:|\n";
  for(int order=0;order<=kMaxOrder;++order)
    out << "| " << order << " | " << common[order].chi2-mode[order].chi2
        << " | " << order << " | " << NestedPValue(common[order],mode[order]) << " |\n";
  for(const auto *fits:{&common,&mode}) for(const auto &fit:*fits) {
    out << "\n## " << SharingName(fit.sharing) << ", P0...P" << fit.order << "\n\n"
        << "| Parameter | Value | Error |\n|---|---:|---:|\n";
    for(size_t i=0;i<fit.parameter.size();++i)
      out << "| " << ParameterName(fit.sharing,fit.order,int(i)) << " | "
          << std::setprecision(9) << fit.parameter[i] << " | " << fit.error[i] << " |\n";
    out << "\nDataset chi-square: ";
    for(int id=0;id<kNData;++id) out << data[id].key << "=" << DataSetChi2(data,id,fit) << (id+1<kNData?", ":".\n");
  }
  out << "\n## Interpretation boundary\n\n"
      << "Rejecting S0 rejects strict factorization of the observed one-dimensional shapes, not the single-Sigma(1670) hypothesis itself. "
      << "S1 can still represent one Sigma(1670) with different P-wave and D-wave decay/acceptance responses. "
      << "Because those responses are unconstrained without multidimensional efficiency information, this fit cannot distinguish S1 from background or an additional resonance.\n\n"
      << "The formation pole is metadata, not an angular-fit parameter, because no invariant-mass axis is available.\n";
}

} // namespace ProductionLegendre

void production_fit(int numberOfStarts=12) {
  using namespace ProductionLegendre;
  gStyle->SetOptStat(0); gStyle->SetOptFit(0);
  const auto formation=LoadFormationInput(); auto data=LoadData();
  std::vector<FitResult> common,mode;
  for(int order=0;order<=kMaxOrder;++order) {
    common.push_back(Fit(data,Sharing::AllChannels,order,numberOfStarts));
    mode.push_back(Fit(data,Sharing::ByDecayMode,order,numberOfStarts));
    std::cout << "P0...P" << order << ": common " << common.back().chi2 << "/" << common.back().ndf
              << ", decay-mode " << mode.back().chi2 << "/" << mode.back().ndf << std::endl;
  }
  TCanvas canvas("c_production","Production Legendre fits",1100,850);
  canvas.Print(Form("%s[",kOutputPdf)); DrawCover(canvas,data,formation,common,mode,numberOfStarts); canvas.Print(kOutputPdf);
  DrawOrderComparison(canvas,data,common,Sharing::AllChannels); canvas.Print(kOutputPdf);
  DrawOrderComparison(canvas,data,mode,Sharing::ByDecayMode); canvas.Print(kOutputPdf);
  canvas.Print(Form("%s]",kOutputPdf));
  WriteRoot(data,formation,common,mode); WriteSummary(data,formation,common,mode,numberOfStarts);
  std::cout << "Wrote Legendre order comparisons to " << kOutputPdf << std::endl;
}
