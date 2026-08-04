// Fit_Sigma1670_Global6.C
// - 모든 파라미터 글로벌(공유)
// - 슬라이더/숫자 변경 시 3x3 전체 즉시 갱신
// - TMInuit로 글로벌 χ² 피팅 버튼 제공
// - 그래프 이름: dsdO_%dMeVc  (대문자 O)
// - 파일: SigmaPlusPiMinus.root, SigmaMinusPiPlus.root, Sigma0Pi0.root

#include <TROOT.h>
#include <TCanvas.h>
#include <TPad.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TFile.h>
#include <TString.h>
#include <TMath.h>
#include <TMinuit.h>
#include <TGClient.h>
#include <TGFrame.h>
#include <TGLabel.h>
#include <TGButton.h> 
#include <TGNumberEntry.h>
#include <TGSlider.h>   // TGHSlider
#include <RQ_OBJECT.h>

#include <map>
#include <vector>
#include <string>
#include <iostream>

using std::vector;
using std::string;

// ---------- Legendre P0..P4 (일부 ROOT 빌드에 TMath::LegendreP가 없어서 직접 구현) ----------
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

// ---------- 간단 D-wave BW (|BW|^2) ----------
static inline double BW_Dwave_modsq(double s, double M, double G){
  const double dm = (M*M - s);
  const double w  = (M*G);
  return 1.0/(dm*dm + w*w);
}

// ---------- 전역(공유) 파라미터 ----------
struct GPars{
  double M    = 1.66;
  double G    = 0.06;
  double r    = 4.0;   // 현재 식에선 미사용(필요시 barrier에 투입)

  // 짝수 L: |BW|^2 항 / 다항식 배경
  double K10  = +0.10;   // A0의 |BW|^2 계수
  double K12  = +0.03;   // A2의 |BW|^2 계수
  double K14  =  0.00;   // A4의 |BW|^2 계수

  double B00  = +0.02;   // A0 배경 상수
  double B01  =  0.00;   // A0 배경 (s-s0) 1차

  double C20  =  0.00;   // A2 배경 상수
  double C21  =  0.00;   // A2 배경 (s-s0) 1차

  double D40  =  0.00;   // A4 배경 상수

  // 홀수 L: Re[BW] 항 (간섭)
  double J1   =  0.00;   // A1 ∝ Re[BW]
  double J3   =  0.00;   // A3 ∝ Re[BW]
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

    // 왼쪽 3x3 캔버스
    fC = new TCanvas("c3x3","3x3 snapshots",720,720);
    fC->Divide(3,3,0.001,0.001);
    for(int i=0;i<9;++i) fPads[i] = (TPad*)fC->cd(i+1);

    // 오른쪽 패널
    TGVerticalFrame* right = new TGVerticalFrame(this, 410, 760);
    AddFrame(right, new TGLayoutHints(kLHintsRight|kLHintsExpandY));

    // 버튼: Save / Fit
    {
      TGHorizontalFrame* b = new TGHorizontalFrame(right);
      right->AddFrame(b, new TGLayoutHints(kLHintsTop|kLHintsExpandX,2,2,4,4));

      auto *save = new TGTextButton(b,"Save PDF (3x3)");
      b->AddFrame(save,new TGLayoutHints(kLHintsLeft,2,2,2,2));
      save->Connect("Clicked()","MyFitViewer",this,"OnSave()");

      auto *fit = new TGTextButton(b,"Fit (global)");
      b->AddFrame(fit,new TGLayoutHints(kLHintsLeft,6,2,2,2));
      fit->Connect("Clicked()","MyFitViewer",this,"OnFit()");

      auto *saveAll = new TGTextButton(b,"Save ALL (per channel)");
      b->AddFrame(saveAll,new TGLayoutHints(kLHintsLeft,6,2,2,2));
      saveAll->Connect("Clicked()","MyFitViewer",this,"OnSaveAll()");
    }

    // 글로벌 파라미터 UI (모두 공유)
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

    // 데이터 로드 (파일/그래프 이름 고정)
    LoadData();

    // 첫 그림
    UpdateAll();

    MapSubwindows();
    Resize(GetDefaultSize());
    MapWindow();

    gSelf = this; // 글로벌 χ²용
  }

  ~MyFitViewer() override {
    Cleanup();
    ClearKeep();
    if(fC){ delete fC; fC=nullptr; }
  }

  // ---------------- slots ----------------
  void OnSave(){ fC->Print("Recon_3x3.pdf"); }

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

  // 클릭 핸들러: 채널별 전체 모멘텀 PDF 저장
  void OnSaveAll(){
    static const char* tag[3] = {"Sigmap_pim","Sigmam_pip","Sigma0_pi0"};

    for(int ic=0; ic<NCHAN; ++ic){
      auto ps = ListMomentaInFile(fFile[ic]);
      if(ps.empty()) continue;

      TString pdf = Form("All_%s.pdf", tag[ic]);
      TCanvas c("c_save","",700,550);

      // open
      c.Print(pdf+"(");
      for(size_t i=0;i<ps.size(); ++i){
	DrawOnePage(ic, ps[i], c);
	c.Print(pdf); // page append
      }
      // close
      c.Print(pdf+"]");
      ::Info("OnSaveAll","Saved %s (%zu pages)", pdf.Data(), ps.size());
    }
  }

  // 글로벌 피팅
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

    // MIGRAD
    double arglist[2]; int ierflg=0;
    arglist[0]=2000; arglist[1]=1.0;
    mn.mnexcm("MIGRAD",arglist,2,ierflg);

    // 결과 읽어서 GUI/모형에 반영
    for(int i=0;i<NPAR;++i){
      double val,err,lo,hi;
      mn.GetParameter(i,val,err);
      ApplyParam(i,val);                 // 내부 파라미터 갱신
      fID2Num[i]->SetNumber(val);        // 숫자 갱신
      SetSliderFromValue(fID2Sld[i],val,fRange[i].first,fRange[i].second);
      // (원하면 에러, 공분산 저장도 가능)
    }
    UpdateAll();
  }

  // ---------------- data & draw ----------------
  void LoadData(){
    for(int ic=0; ic<NCHAN; ++ic){
      TFile *fin = TFile::Open(fFile[ic], "READ");
      if(!fin || fin->IsZombie()){
        std::cerr << "[WARN] cannot open " << fFile[ic] << "\n";
        continue;
      }
      for(int ip=0; ip<NP; ++ip){
        const int idx = ic*NP + ip;
        TString gname = Form("dsdO_%dMeVc", fPMeV[ip]);   // <-- 대문자 O
        TGraphErrors* gr = dynamic_cast<TGraphErrors*>(fin->Get(gname));
        if(gr){
          fData[idx]  = (TGraphErrors*)gr->Clone(Form("data_%d_%d",ic,ip));
          fModel[idx] = new TGraph();
        }else{
          std::cerr << "[MISS] " << fFile[ic] << " : " << gname << "\n";
          fData[idx]=nullptr; fModel[idx]=new TGraph();
        }
      }
      fin->Close(); delete fin;
    }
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
          fData[k]->GetXaxis()->SetTitle("cos#theta");
          fData[k]->GetYaxis()->SetTitle("d#sigma/d#Omega (mb/sr)");
          fData[k]->SetTitle(Form("%s  p=%d MeV/c",
            (ic==0?"Sigmap_pim":(ic==1?"Sigmam_pip":"Sigma0_pi0")), fPMeV[ip]));
        }

        // 모델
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

  // =================== 글로벌 χ² (TMinuit FCN) ===================
  static void FCN(Int_t&, Double_t*, Double_t &f, Double_t *par, Int_t){
    // par[] -> 임시 GPars 만들기
    GPars P = UnpackPars(par);

    double chi2 = 0.0;
    for(int ic=0; ic<NCHAN; ++ic){
      for(int ip=0; ip<NP; ++ip){
        int k = ic*NP+ip;
        if(!gSelf->fData[k]) continue;

        double s = gSelf->s_from_pMeV(gSelf->fPMeV[ip]);
        auto *gr = gSelf->fData[k];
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
    }
    f = chi2;
  }

  // --------------- 파라미터 포장/해제, 이름 ---------------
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
  // ============ UI & 상태 ============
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
  GPars         fPar;

  // 위젯 매핑
  std::map<TGNumberEntry*, int> fNum2ID;
  std::map<TGHSlider*,    int> fSld2ID;
  std::map<int, TGNumberEntry*> fID2Num;
  std::map<int, TGHSlider*>     fID2Sld;
  std::map<int, std::pair<double,double>> fRange;

  // 전역 인스턴스 (TMInuit FCN 접근용)
  static MyFitViewer* gSelf;

  // ---------- UI 유틸 ----------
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

    // ▼ 페이지를 새로 그릴 때마다 이전에 만든 모델 그래프 제거
    ClearKeep();

    TFile f(fFile[ic], "READ");
    TString gname = Form("dsdO_%dMeVc", pMeV); // O는 대문자
    auto *gr = dynamic_cast<TGraphErrors*>(f.Get(gname));
    if(!gr){ c.Update(); return; }

    gr->SetMarkerStyle(20);
    gr->SetMarkerSize(1.1);
    gr->SetLineColor(kBlack);
    gr->Draw("AP");
    gr->GetXaxis()->SetTitle("cos#theta");
    gr->GetYaxis()->SetTitle("d#sigma/d#Omega (mb/sr)");
    gr->SetTitle(Form("%s  p=%d MeV/c",
		      (ic==0?"Sigmap_pim":(ic==1?"Sigmam_pip":"Sigma0_pi0")), pMeV));

    // --- 모델 곡선: 힙에 생성 + 컨테이너에 저장해서 수명 유지
    const int N=200;
    auto *gm = new TGraph(N);
    fKeep.push_back(gm);           // 수명 유지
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


// 정적 포인터 초기화
MyFitViewer* MyFitViewer::gSelf = nullptr;

// 엔트리
void fit_formation_global(){
  new MyFitViewer("Global fit viewer");
}
