#include <TROOT.h>
#include <TAxis.h>
#include <TCanvas.h>
#include <TPad.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TFile.h>
#include <TString.h>
#include <TMath.h>
#include <TMinuit.h>
#include <TDatime.h>
#include <TPaveText.h>
#include <TH2D.h>
#include <TMarker.h>
#include <TLatex.h>
#include <TDecompSVD.h>
#include <TMatrixD.h>
#include <TVectorD.h>
#include <TGClient.h>
#include <TGFrame.h>
#include <TGLabel.h>
#include <TGButton.h> 
#include <TGNumberEntry.h>
#include <TGSlider.h>   // TGHSlider
#include <RQ_OBJECT.h>

#include <algorithm>
#include <map>
#include <vector>
#include <string>
#include <iostream>

using std::vector;
using std::string;

static inline double LegendreP(int L, double x){
  switch(L){
    case 0: return 1.0;
    case 1: return x;
    case 2: return 0.5*(3*x*x-1.0);
    case 3: return 0.5*(5*x*x*x-3*x);
    case 4: return 0.125*(35*pow(x,4)-30*x*x+3);
    default: return 0.0;
  }
}

static inline double BW_Dwave_modsq(double s, double M, double G){
  const double dm = (M*M - s);
  const double w  = (M*G);
  return 1.0/(dm*dm + w*w);
}

struct GPars{
  // Initial values from the 57-distribution (all-momentum) global fit.
  double M    = 1.68958;
  double G    = 0.0766386;
  double r    = 4.0;   // not used

  //Even L
  double K10  =  0.00217763;
  double K12  =  0.000502017;
  double K14  = -0.0000619395;

  double B00  =  0.0531824;
  double B01  = -0.491873;

  double C20  =  0.171978;
  double C21  =  0.0170723;

  double D40  = -0.0517161;

  //Odd L
  double J1   = -0.0257521;   // A1 ∝ Re[BW]
  double J3   = -0.0325621;   // A3 ∝ Re[BW]
};

// ---------- A0..A4 & dσ/dΩ ----------
static inline void AL_model(const GPars& P, double s,
                            double &A0,double &A1,double &A2,double &A3,double &A4)
{
  const double s0  = 1.67*1.67;
  const double BW2 = BW_Dwave_modsq(s, P.M, P.G);
  const double ReBW= (P.M*P.M - s)/((P.M*P.M - s)*(P.M*P.M - s) + (P.M*P.G)*(P.M*P.G));

  A0 = (P.B00 + P.B01*(s - s0)) + P.K10*BW2;
  A1 = P.J1 * ReBW;
  A2 = (P.C20 + P.C21*(s - s0)) + P.K12*BW2;
  A3 = P.J3 * ReBW;
  A4 = (P.D40) + P.K14*BW2;
}

static inline double dsdO_model(const GPars& P, double s, double costh){
  double A0,A1,A2,A3,A4; AL_model(P,s,A0,A1,A2,A3,A4);
  return A0*LegendreP(0,costh) + A1*LegendreP(1,costh) + A2*LegendreP(2,costh)
       + A3*LegendreP(3,costh) + A4*LegendreP(4,costh);
}

// ===================================================================
//                         Viewer + Global Fit
// ===================================================================
class MyFitViewer : public TGMainFrame {
  RQ_OBJECT("MyFitViewer")
public:
  MyFitViewer(const char* title="Global fit viewer")
  : TGMainFrame(gClient->GetRoot(), 1150, 770)
  {
    SetWindowName(title);

    fC = new TCanvas("c3x3","3x3 snapshots",720,720);
    fC->Divide(3,3,0.001,0.001);
    for(int i=0;i<9;++i) fPads[i] = (TPad*)fC->cd(i+1);

    TGVerticalFrame* right = new TGVerticalFrame(this, 410, 760);
    AddFrame(right, new TGLayoutHints(kLHintsRight|kLHintsExpandY));

    {
      TGHorizontalFrame* b = new TGHorizontalFrame(right);
      right->AddFrame(b, new TGLayoutHints(kLHintsTop|kLHintsExpandX,2,2,4,4));

      auto *fit = new TGTextButton(b,"Fit (global)");
      b->AddFrame(fit,new TGLayoutHints(kLHintsLeft,2,2,2,2));
      fit->Connect("Clicked()","MyFitViewer",this,"OnFit()");

      auto *scan = new TGTextButton(b,"Scan M-G");
      b->AddFrame(scan,new TGLayoutHints(kLHintsLeft,6,2,2,2));
      scan->Connect("Clicked()","MyFitViewer",this,"OnScanMG()");

      auto *saveAll = new TGTextButton(b,"Save ALL (per channel)");
      b->AddFrame(saveAll,new TGLayoutHints(kLHintsLeft,6,2,2,2));
      saveAll->Connect("Clicked()","MyFitViewer",this,"OnSaveAll()");
    }

    //Global Parameter
    AddParam(right,"M [GeV]"     , PID_M   , fPar.M , 1.63,1.72, 3);
    AddParam(right,"Gamma [GeV]" , PID_G   , fPar.G , 0.01,0.2, 4);
    AddParam(right,"r [GeV^{-1}]", PID_r   , fPar.r , 0.5 ,8.0 ,  2);

    right->AddFrame(new TGLabel(right,"|BW|^{2} terms + background (even L)"),
                    new TGLayoutHints(kLHintsTop|kLHintsExpandX,2,2,8,4));

    AddParam(right,"K10 (A0 |BW|^2)", PID_K10, fPar.K10, -1.0,1.0, 3);
    AddParam(right,"K12 (A2 |BW|^2)", PID_K12, fPar.K12, -1.0,1.0, 3);
    AddParam(right,"K14 (A4 |BW|^2)", PID_K14, fPar.K14, -1.0,1.0, 3);

    AddParam(right,"B00 (A0 const)", PID_B00, fPar.B00, -1.0,1.0, 3);
    AddParam(right,"B01 (A0 lin)" ,  PID_B01, fPar.B01, -1.0,1.0, 3);

    AddParam(right,"C20 (A2 const)", PID_C20, fPar.C20, -1.0,1.0, 3);
    AddParam(right,"C21 (A2 lin)" ,  PID_C21, fPar.C21, -1.0,1.0, 3);

    AddParam(right,"D40 (A4 const)", PID_D40, fPar.D40, -1.0,1.0, 3);

    right->AddFrame(new TGLabel(right,"Re[BW] interference (odd L)"),
                    new TGLayoutHints(kLHintsTop|kLHintsExpandX,2,2,8,4));

    AddParam(right,"J1 (A1 ReBW)",  PID_J1, fPar.J1,  -0.5,0.5, 3);
    AddParam(right,"J3 (A3 ReBW)",  PID_J3, fPar.J3,  -0.5,0.5, 3);

    LoadData();

    UpdateAll();

    MapSubwindows();
    Resize(GetDefaultSize());
    MapWindow();

    gSelf = this; 
  }

  ~MyFitViewer() override {
    Cleanup();
    ClearKeep();
    if(fC){ delete fC; fC=nullptr; }
  }

  // ---------------- slots ----------------
  void OnNumChanged(){
    TGNumberEntry* src = (TGNumberEntry*)gTQSender;
    int id = fNum2ID[src];
    double v = src->GetNumber();
    ApplyParam(id, v);
    SetSliderFromValue(fID2Sld[id], v, fRange[id].first, fRange[id].second);
    UpdateAll();
  }
  void OnSldChanged(Int_t pos){
    TGHSlider* src = (TGHSlider*)gTQSender;
    int id = fSld2ID[src];
    double v = ValueFromSlider(pos, fRange[id].first, fRange[id].second);
    ApplyParam(id,v);
    fID2Num[id]->SetNumber(v);
    UpdateAll();
  }

  void OnSaveAll(){
    static const char* tag[3] = {"Sigmap_pim","Sigmam_pip","Sigma0_pi0"};

    for(int ic=0; ic<NCHAN; ++ic){
      auto ps = ListMomentaInFile(fFile[ic]);
      if(ps.empty()) continue;

      TString pdf = Form("All_%s.pdf", tag[ic]);
      TCanvas c("c_save","",700,550);

      c.Print(pdf+"[");
      DrawCoverPage(ic, ps, c);
      c.Print(pdf);
      for(size_t i=0;i<ps.size(); ++i){
	DrawOnePage(ic, ps[i], c);
	c.Print(pdf); // page append
      }
      c.Print(pdf+"]");
      ::Info("OnSaveAll","Saved %s (1 cover + %zu data pages)",
             pdf.Data(), ps.size());
    }
  }

  // Global Fitting
  void OnFit(){
    const int NPAR = NParam;
    TMinuit mn(NPAR);
    mn.SetPrintLevel(1);
    mn.SetFCN(FCN);

    auto par = PackPars();
    auto rng = fRange; // low/high

    for(int i=0;i<NPAR;++i){
      TString name = ParamName(i);
      double start = par[i];
      double step  = (rng[i].second - rng[i].first)/100.0;
      if(step<=0) step = 0.001;
      mn.DefineParameter(i, name, start, step, rng[i].first, rng[i].second);
    }
    // r is not present in AL_model; leaving it free makes the covariance
    // matrix singular without changing chi2.
    mn.FixParameter(PID_r);

    // MIGRAD
    double arglist[2]; int ierflg=0;
    arglist[0]=200000; arglist[1]=1.0;
    mn.mnexcm("MIGRAD",arglist,2,ierflg);

    double amin=0.0, edm=0.0, errdef=0.0;
    int nvpar=0, nparx=0, istat=0;
    mn.mnstat(amin,edm,errdef,nvpar,nparx,istat);
    std::cout << "[GLOBAL FIT] data sets=" << fFitData.size()
              << ", points=" << CountFitPoints()
              << ", chi2=" << amin
              << ", ndf=" << CountFitPoints()-nvpar
              << ", Minuit covariance status=" << istat << std::endl;

    for(int i=0;i<NPAR;++i){
      double val,err,lo,hi;
      mn.GetParameter(i,val,err);
      ApplyParam(i,val);               
      fID2Num[i]->SetNumber(val);      
      SetSliderFromValue(fID2Sld[i],val,fRange[i].first,fRange[i].second);
    }
    UpdateAll();
  }

  // Profile chi2 scan: M and Gamma are placed on a grid, while all ten
  // parameters that enter the model linearly are solved by weighted SVD at
  // every grid point. This exposes competing minima without start-value bias.
  void OnScanMG(){
    constexpr int nM = 61;
    constexpr int nG = 61;
    const double mMin=fRange[PID_M].first, mMax=fRange[PID_M].second;
    const double gMin=fRange[PID_G].first, gMax=fRange[PID_G].second;

    auto *chi2Map = new TH2D("h_chi2_M_G",
      "Profile #chi^{2};M [GeV];#Gamma [GeV]",
      nM,mMin,mMax,nG,gMin,gMax);
    chi2Map->SetDirectory(nullptr);

    double bestChi2=1.0e300, bestM=0.0, bestG=0.0;
    std::vector<double> bestLinear;
    for(int iM=1;iM<=nM;++iM){
      const double mass=chi2Map->GetXaxis()->GetBinCenter(iM);
      for(int iG=1;iG<=nG;++iG){
        const double width=chi2Map->GetYaxis()->GetBinCenter(iG);
        std::vector<double> linear;
        const double chi2=ProfileChi2(mass,width,&linear);
        chi2Map->SetBinContent(iM,iG,chi2);
        if(chi2<bestChi2){
          bestChi2=chi2; bestM=mass; bestG=width;
          bestLinear=linear;
        }
      }
      if(iM==1 || iM%10==0 || iM==nM)
        std::cout << "[M-G SCAN] row " << iM << "/" << nM << std::endl;
    }

    auto *deltaMap=static_cast<TH2D*>(chi2Map->Clone("h_delta_chi2_M_G"));
    deltaMap->SetDirectory(nullptr);
    deltaMap->SetTitle("Profile #Delta#chi^{2};M [GeV];#Gamma [GeV]");
    for(int ix=1;ix<=nM;++ix)
      for(int iy=1;iy<=nG;++iy)
        deltaMap->SetBinContent(ix,iy,chi2Map->GetBinContent(ix,iy)-bestChi2);

    TCanvas canvas("c_chi2_M_G","M-G profile scan",1200,520);
    canvas.Divide(2,1);
    canvas.cd(1);
    gPad->SetRightMargin(0.16);
    chi2Map->Draw("COLZ");
    TMarker bestMarker1(bestM,bestG,29);
    bestMarker1.SetMarkerColor(kMagenta+2);
    bestMarker1.SetMarkerSize(2.0);
    bestMarker1.Draw("SAME");
    TLatex label;
    label.SetNDC(); label.SetTextSize(0.035);
    label.DrawLatex(0.13,0.94,Form("minimum: #chi^{2}=%.2f, M=%.5f, #Gamma=%.5f",
                                  bestChi2,bestM,bestG));

    canvas.cd(2);
    gPad->SetRightMargin(0.16);
    deltaMap->SetMaximum(15.0);
    deltaMap->Draw("COLZ");
    const double levels[] = {2.30,6.18,11.83};
    auto *contours=static_cast<TH2D*>(deltaMap->Clone("h_delta_chi2_contours"));
    contours->SetDirectory(nullptr);
    contours->SetContour(3,levels);
    contours->SetLineColor(kBlack);
    contours->SetLineWidth(2);
    contours->Draw("CONT3 SAME");
    TMarker bestMarker2(bestM,bestG,29);
    bestMarker2.SetMarkerColor(kMagenta+2);
    bestMarker2.SetMarkerSize(2.0);
    bestMarker2.Draw("SAME");
    label.DrawLatex(0.13,0.94,"Contours: 68.3%, 95.4%, 99.7% CL (2 parameters)");
    canvas.Print("Formation_Chi2_M_G.pdf");

    TFile output("Formation_Chi2_M_G.root","RECREATE");
    chi2Map->Write();
    deltaMap->Write();
    contours->Write();
    output.Close();

    std::cout << "[M-G SCAN] best grid point: chi2=" << bestChi2
              << ", M=" << bestM << " GeV, Gamma=" << bestG << " GeV\n";
    PrintProfileParameters(bestLinear);
    std::cout << "[M-G SCAN] wrote Formation_Chi2_M_G.pdf and .root" << std::endl;
    delete contours;
    delete deltaMap;
    delete chi2Map;
  }

  // ---------------- data & draw ----------------
  void LoadData(){
    // Keep the 3x3 canvas as a compact preview. The global-fit container,
    // fFitData, receives every dsdO_*MeVc graph found in all three files.
    for(int k=0; k<NCHAN*NP; ++k) fModel[k] = new TGraph();

    for(int ic=0; ic<NCHAN; ++ic){
      TFile *fin = TFile::Open(fFile[ic], "READ");
      if(!fin || fin->IsZombie()){
        std::cerr << "[WARN] cannot open " << fFile[ic] << "\n";
        continue;
      }
      const auto momenta = ListMomentaInFile(fFile[ic]);
      for(const int momentum : momenta){
        TString gname = Form("dsdO_%dMeVc", momentum);
        TGraphErrors* gr = dynamic_cast<TGraphErrors*>(fin->Get(gname));
        if(!gr){
          std::cerr << "[MISS] " << fFile[ic] << " : " << gname << "\n";
          continue;
        }

        auto *fitGraph = static_cast<TGraphErrors*>(
          gr->Clone(Form("fit_data_ch%d_%dMeVc", ic, momentum)));
        fFitData.push_back({ic, momentum, fitGraph});

        for(int ip=0; ip<NP; ++ip){
          if(momentum == fPMeV[ip]) fData[ic*NP + ip] = fitGraph;
        }
      }
      fin->Close(); delete fin;
    }
    std::cout << "[LOAD] " << fFitData.size()
              << " angular distributions (" << CountFitPoints()
              << " points) loaded for the global fit" << std::endl;
  }

  double s_from_pMeV(int pMeV) const {
    
    const double mp = 0.9382720813;  
    const double mK = 0.493677;      

    const double p = 1.0e-3 * pMeV;  
    const double EK = std::sqrt(p*p + mK*mK);

    return mp*mp + mK*mK + 2.0*mp*EK;
  }

  void UpdateAll(){
    for(int ic=0; ic<NCHAN; ++ic){
      for(int ip=0; ip<NP; ++ip){
        int k = ic*NP + ip;
        fPads[k]->cd();
        fPads[k]->Clear();

        if(fData[k]){
          fData[k]->SetMarkerStyle(20);
          fData[k]->SetMarkerSize(1.1);
          fData[k]->SetMarkerColor(kBlack);
          fData[k]->SetLineColor(kBlack);
          fData[k]->Draw("AP");
          fData[k]->SetMinimum(0.0);
          fData[k]->GetXaxis()->SetTitle("cos#theta");
          fData[k]->GetYaxis()->SetTitle("d#sigma/d#Omega (mb/sr)");
          fData[k]->SetTitle(Form("%s  p=%d MeV/c",
            (ic==0?"Sigmap_pim":(ic==1?"Sigmam_pip":"Sigma0_pi0")), fPMeV[ip]));
        }

        // Model
        const int N=200;
        double s = s_from_pMeV(fPMeV[ip]);
        TGraph* gm = fModel[k]; gm->Set(N);
        for(int i=0;i<N;++i){
          double x = -1.0 + 2.0*i/(N-1.0);
          double y = dsdO_model(fPar, s, x);
          gm->SetPoint(i,x,y);
        }
        gm->SetLineColor(kRed+1); gm->SetLineWidth(2);
        gm->Draw(fData[k]?"Lsame":"AL");
      }
    }
    fC->Modified(); fC->Update();
  }

  // =================== Global χ² (TMinuit FCN) ===================
  static void FCN(Int_t&, Double_t*, Double_t &f, Double_t *par, Int_t){
    GPars P = UnpackPars(par);

    double chi2 = 0.0;
    for(const auto &dataset : gSelf->fFitData){
        double s = gSelf->s_from_pMeV(dataset.momentumMeV);
        auto *gr = dataset.graph;
        int n = gr->GetN();
        for(int i=0;i<n;++i){
          double x,y; gr->GetPoint(i,x,y);
          double ey = gr->GetErrorY(i);
          if(ey<=0) ey = 0.02; // 안전망
          double yth = dsdO_model(P, s, x);
          double r   = (y - yth)/ey;
          chi2 += r*r;
        }
    }
    f = chi2;
  }

  enum ParamID {
    PID_M=0, PID_G,  PID_r,
    PID_K10,PID_K12,PID_K14,
    PID_B00,PID_B01,PID_C20,PID_C21,
    PID_D40,PID_J1, PID_J3,
    NParam
  };

  static GPars UnpackPars(const double* p){
    GPars P;
    P.M=p[PID_M]; P.G=p[PID_G]; P.r=p[PID_r];
    P.K10=p[PID_K10]; P.K12=p[PID_K12]; P.K14=p[PID_K14];
    P.B00=p[PID_B00]; P.B01=p[PID_B01]; P.C20=p[PID_C20]; P.C21=p[PID_C21];
    P.D40=p[PID_D40]; P.J1=p[PID_J1];   P.J3=p[PID_J3];
    return P;
  }
  vector<double> PackPars() const {
    vector<double> v(NParam);
    v[PID_M]=fPar.M; v[PID_G]=fPar.G; v[PID_r]=fPar.r;
    v[PID_K10]=fPar.K10; v[PID_K12]=fPar.K12; v[PID_K14]=fPar.K14;
    v[PID_B00]=fPar.B00; v[PID_B01]=fPar.B01;
    v[PID_C20]=fPar.C20; v[PID_C21]=fPar.C21;
    v[PID_D40]=fPar.D40; v[PID_J1]=fPar.J1; v[PID_J3]=fPar.J3;
    return v;
  }
  static TString ParamName(int id){
    switch(id){
      case PID_M: return "M";
      case PID_G: return "Gamma";
      case PID_r: return "r";
      case PID_K10: return "K10";
      case PID_K12: return "K12";
      case PID_K14: return "K14";
      case PID_B00: return "B00";
      case PID_B01: return "B01";
      case PID_C20: return "C20";
      case PID_C21: return "C21";
      case PID_D40: return "D40";
      case PID_J1 : return "J1";
      case PID_J3 : return "J3";
      default: return "par";
    }
  }

private:
  struct FitDataSet {
    int channel;
    int momentumMeV;
    TGraphErrors *graph;
  };

  TCanvas* fC=nullptr; TPad* fPads[9]{};
  static constexpr int NCHAN=3;
  static constexpr int NP=3;
  std::vector<TObject*> fKeep;
  //int fPMeV[NP] = {793, 773, 761};
  int fPMeV[NP] = {740,637,475};
  TString fFile[3] = {
    "../data/SigmaPlusPiMinus.root",
    "../data/SigmaMinusPiPlus.root",
    "../data/Sigma0Pi0.root"
  };
  TGraphErrors* fData[9]{};
  TGraph*       fModel[9]{};
  std::vector<FitDataSet> fFitData;
  GPars         fPar;

  std::map<TGNumberEntry*, int> fNum2ID;
  std::map<TGHSlider*,    int> fSld2ID;
  std::map<int, TGNumberEntry*> fID2Num;
  std::map<int, TGHSlider*>     fID2Sld;
  std::map<int, std::pair<double,double>> fRange;

  static MyFitViewer* gSelf;

  int CountFitPoints() const {
    int count = 0;
    for(const auto &dataset : fFitData)
      if(dataset.graph) count += dataset.graph->GetN();
    return count;
  }

  double CurrentChi2() const {
    double chi2 = 0.0;
    for(const auto &dataset : fFitData){
      const double s = s_from_pMeV(dataset.momentumMeV);
      for(int i=0; i<dataset.graph->GetN(); ++i){
        double x=0.0, y=0.0;
        dataset.graph->GetPoint(i,x,y);
        double ey = dataset.graph->GetErrorY(i);
        if(ey<=0.0) ey=0.02;
        const double pull = (y-dsdO_model(fPar,s,x))/ey;
        chi2 += pull*pull;
      }
    }
    return chi2;
  }

  double ProfileChi2(double mass, double width,
                     std::vector<double> *coefficients=nullptr) const
  {
    constexpr int nLinear=10;
    TMatrixD normal(nLinear,nLinear);
    TVectorD rhs(nLinear);
    double yWy=0.0;
    const double s0=1.67*1.67;

    for(const auto &dataset : fFitData){
      const double s=s_from_pMeV(dataset.momentumMeV);
      const double dm=mass*mass-s;
      const double denominator=dm*dm+(mass*width)*(mass*width);
      const double bw2=1.0/denominator;
      const double reBW=dm/denominator;
      for(int i=0;i<dataset.graph->GetN();++i){
        double x=0.0,y=0.0;
        dataset.graph->GetPoint(i,x,y);
        double ey=dataset.graph->GetErrorY(i);
        if(ey<=0.0) ey=0.02;
        const double p0=LegendreP(0,x), p1=LegendreP(1,x);
        const double p2=LegendreP(2,x), p3=LegendreP(3,x);
        const double p4=LegendreP(4,x);
        // Column order follows K10,K12,K14,B00,B01,C20,C21,D40,J1,J3.
        const double basis[nLinear] = {
          bw2*p0/ey, bw2*p2/ey, bw2*p4/ey,
          p0/ey, (s-s0)*p0/ey, p2/ey, (s-s0)*p2/ey, p4/ey,
          reBW*p1/ey, reBW*p3/ey
        };
        const double weightedY=y/ey;
        yWy+=weightedY*weightedY;
        for(int j=0;j<nLinear;++j){
          rhs(j)+=basis[j]*weightedY;
          for(int k=0;k<=j;++k) normal(j,k)+=basis[j]*basis[k];
        }
      }
    }

    for(int j=0;j<nLinear;++j)
      for(int k=0;k<j;++k) normal(k,j)=normal(j,k);

    // Scale the normal equations to a correlation-like matrix before SVD.
    // This is important because the BW^2 and polynomial columns have very
    // different magnitudes.
    double scale[nLinear];
    TMatrixD scaledNormal(nLinear,nLinear);
    TVectorD scaledRhs(nLinear);
    for(int j=0;j<nLinear;++j) scale[j]=std::sqrt(normal(j,j));
    for(int j=0;j<nLinear;++j){
      if(!(scale[j]>0.0)) return 1.0e300;
      scaledRhs(j)=rhs(j)/scale[j];
      for(int k=0;k<nLinear;++k)
        scaledNormal(j,k)=normal(j,k)/(scale[j]*scale[k]);
    }

    TDecompSVD decomposition(scaledNormal);
    Bool_t ok=kFALSE;
    const TVectorD scaledSolution=decomposition.Solve(scaledRhs,ok);
    if(!ok) return 1.0e300;

    TVectorD solution(nLinear);
    for(int j=0;j<nLinear;++j) solution(j)=scaledSolution(j)/scale[j];

    double chi2=yWy;
    for(int j=0;j<nLinear;++j){
      chi2-=2.0*solution(j)*rhs(j);
      for(int k=0;k<nLinear;++k)
        chi2+=solution(j)*normal(j,k)*solution(k);
    }
    if(coefficients){
      coefficients->resize(nLinear);
      for(int i=0;i<nLinear;++i) (*coefficients)[i]=solution(i);
    }
    return chi2;
  }

  void PrintProfileParameters(const std::vector<double> &p) const
  {
    if(p.size()!=10) return;
    const char *names[] = {"K10","K12","K14","B00","B01",
                           "C20","C21","D40","J1","J3"};
    std::cout << "[M-G SCAN] profiled linear parameters:";
    for(int i=0;i<10;++i) std::cout << " " << names[i] << "=" << p[i];
    std::cout << std::endl;
  }

  void DrawCoverPage(int channel, const std::vector<int> &momenta, TCanvas &c)
  {
    static const char* channelName[3] = {
      "#Sigma^{+}#pi^{-}", "#Sigma^{-}#pi^{+}", "#Sigma^{0}#pi^{0}"
    };

    c.Clear();
    c.cd();
    auto *text = new TPaveText(0.07,0.06,0.93,0.94,"NDC");
    text->SetFillColor(kWhite);
    text->SetBorderSize(0);
    text->SetTextAlign(12);
    text->SetTextFont(42);
    text->SetTextSize(0.026);

    TDatime now;
    text->AddText("#Sigma(1670) formation global-fit report");
    text->AddText(Form("Generated: %s",now.AsSQLString()));
    text->AddText(Form("Channel: K^{-}p #rightarrow %s",channelName[channel]));
    text->AddText(Form("Input file: %s",fFile[channel].Data()));

    TString momentumLine = "Momentum pages [MeV/c]: ";
    for(size_t i=0;i<momenta.size();++i){
      momentumLine += Form("%d",momenta[i]);
      if(i+1<momenta.size()) momentumLine += ", ";
      if((i+1)%10==0 && i+1<momenta.size()){
        text->AddText(momentumLine);
        momentumLine = "                              ";
      }
    }
    text->AddText(momentumLine);
    text->AddText(Form("Global-fit sample: %zu distributions, %d points, 3 charge channels",
                       fFitData.size(),CountFitPoints()));
    text->AddText(Form("Current global #chi^{2}/ndf: %.2f/%d",
                       CurrentChi2(),CountFitPoints()-(NParam-1)));
    text->AddText("Model: d#sigma/d#Omega = #Sigma_{L=0}^{4} A_{L}(s)P_{L}(cos#theta)");
    text->AddText("Parameters at save time:");
    text->AddText(Form("M = %.7g GeV,   #Gamma = %.7g GeV,   r = %.7g GeV^{-1} (fixed/unused)",
                       fPar.M,fPar.G,fPar.r));
    text->AddText(Form("K10 = %.7g,   K12 = %.7g,   K14 = %.7g",
                       fPar.K10,fPar.K12,fPar.K14));
    text->AddText(Form("B00 = %.7g,   B01 = %.7g",
                       fPar.B00,fPar.B01));
    text->AddText(Form("C20 = %.7g,   C21 = %.7g,   D40 = %.7g",
                       fPar.C20,fPar.C21,fPar.D40));
    text->AddText(Form("J1 = %.7g,   J3 = %.7g",fPar.J1,fPar.J3));
    text->Draw();
    c.Modified();
    c.Update();
  }

  void AddParam(TGVerticalFrame* parent, const char* label, int id,
                double init, double lo, double hi, int prec=3)
  {
    TGHorizontalFrame* row = new TGHorizontalFrame(parent);
    parent->AddFrame(row,new TGLayoutHints(kLHintsTop|kLHintsExpandX,2,2,2,1));

    auto *lab = new TGLabel(row,label);
    row->AddFrame(lab,new TGLayoutHints(kLHintsLeft,2,6,2,2));

    auto *num = new TGNumberEntry(row, init, 10, -1,
                    TGNumberFormat::kNESReal,
                    TGNumberFormat::kNEAAnyNumber,
                    TGNumberFormat::kNELLimitMinMax, lo, hi);
    num->SetNumStyle(TGNumberFormat::kNESReal);
    num->SetNumAttr(TGNumberFormat::kNEAAnyNumber);
    num->SetFormat(TGNumberFormat::kNESReal);
    row->AddFrame(num,new TGLayoutHints(kLHintsLeft,2,2,2,2));
    num->Connect("ValueSet(Long_t)","MyFitViewer",this,"OnNumChanged()");

    auto *sld = new TGHSlider(row, 100, kSlider1 | kHorizontalFrame);
    row->AddFrame(sld,new TGLayoutHints(kLHintsExpandX,6,2,8,2));
    sld->Connect("PositionChanged(Int_t)","MyFitViewer",this,"OnSldChanged(Int_t)");

    fNum2ID[num]=id; fSld2ID[sld]=id; fID2Num[id]=num; fID2Sld[id]=sld; fRange[id]={lo,hi};
    SetSliderFromValue(sld, init, lo, hi);
  }

  static inline void SetSliderFromValue(TGHSlider* sld, double v, double lo, double hi){
    int pos = (int) TMath::Nint( 100.0*(v-lo)/(hi-lo) );
    if(pos<0) pos=0; if(pos>100) pos=100;
    sld->SetPosition(pos);
  }
  static inline double ValueFromSlider(Int_t pos, double lo, double hi){
    if(pos<0) pos=0; if(pos>100) pos=100;
    return lo + (hi-lo)*(pos/100.0);
  }
  void ApplyParam(int id, double v){
    switch(id){
      case PID_M:   fPar.M=v;   break;
      case PID_G:   fPar.G=v;   break;
      case PID_r:   fPar.r=v;   break;
      case PID_K10: fPar.K10=v; break;
      case PID_K12: fPar.K12=v; break;
      case PID_K14: fPar.K14=v; break;
      case PID_B00: fPar.B00=v; break;
      case PID_B01: fPar.B01=v; break;
      case PID_C20: fPar.C20=v; break;
      case PID_C21: fPar.C21=v; break;
      case PID_D40: fPar.D40=v; break;
      case PID_J1:  fPar.J1=v;  break;
      case PID_J3:  fPar.J3=v;  break;
      default: break;
    }
  }
  std::vector<int> ListMomentaInFile(const char* fname){
    std::vector<int> out;
    TFile f(fname,"READ");
    if(f.IsZombie()) return out;
    TIter next(f.GetListOfKeys()); TObject* k;
    while((k=next())){
      const char* nm = k->GetName();
      int p=0;
      if (sscanf(nm,"dsdO_%dMeVc",&p)==1) out.push_back(p);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
  }

  void ClearKeep()
  {
    for (auto *o : fKeep) delete o;
    fKeep.clear();
  }
  //void MyFitViewer::DrawOnePage(int ic, int pMeV, TCanvas &c)
  void DrawOnePage(int ic, int pMeV, TCanvas &c)
  {
    c.Clear(); c.cd();

    ClearKeep();

    TFile f(fFile[ic], "READ");
    TString gname = Form("dsdO_%dMeVc", pMeV); // O는 대문자
    auto *gr = dynamic_cast<TGraphErrors*>(f.Get(gname));
    if(!gr){ c.Update(); return; }

    gr->SetMarkerStyle(20);
    gr->SetMarkerSize(1.1);
    gr->SetLineColor(kBlack);
    gr->Draw("AP");
    gr->SetMinimum(0.0);
    gr->GetXaxis()->SetTitle("cos#theta");
    gr->GetYaxis()->SetTitle("d#sigma/d#Omega (mb/sr)");
    gr->SetTitle(Form("%s  p=%d MeV/c",
		      (ic==0?"Sigmap_pim":(ic==1?"Sigmam_pip":"Sigma0_pi0")), pMeV));

    const int N=200;
    auto *gm = new TGraph(N);
    fKeep.push_back(gm);       
    gm->SetLineColor(kRed+1);
    gm->SetLineWidth(2);

    double s = s_from_pMeV(pMeV);
    for(int i=0;i<N;++i){
      double x = -1.0 + 2.0*i/(N-1.0);
      double y = dsdO_model(fPar, s, x);
      gm->SetPoint(i,x,y);
    }
    gm->Draw("Lsame");

    c.Modified(); c.Update();
  }
 
};


MyFitViewer* MyFitViewer::gSelf = nullptr;

void fit_formation_global(){
  new MyFitViewer("Global fit viewer");
}
