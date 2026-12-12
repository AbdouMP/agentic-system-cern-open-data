// Validation of the two-photon selection with the official CMS software (CMSSW_5_3_32).
// One tree entry per event that holds a photon pair (pt > 25, 20 GeV, mass > 85 GeV).
#include <vector>
#include <string>
#include <cmath>
#include "TTree.h"
#include "TLorentzVector.h"
#include "FWCore/Framework/interface/EDAnalyzer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Common/interface/TriggerNames.h"
#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/Common/interface/TriggerResults.h"
#include "DataFormats/Math/interface/deltaR.h"
#include "DataFormats/EgammaCandidates/interface/Photon.h"
#include "DataFormats/EgammaCandidates/interface/PhotonFwd.h"
#include "DataFormats/EgammaCandidates/interface/GsfElectron.h"
#include "DataFormats/EgammaCandidates/interface/GsfElectronFwd.h"
#include "DataFormats/EgammaCandidates/interface/Conversion.h"
#include "DataFormats/EgammaCandidates/interface/ConversionFwd.h"
#include "DataFormats/GsfTrackReco/interface/GsfTrack.h"
#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/VertexReco/interface/Vertex.h"
#include "DataFormats/VertexReco/interface/VertexFwd.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"
#include "RecoEgamma/EgammaTools/interface/ConversionTools.h"
#include "EgammaAnalysis/ElectronTools/interface/PFIsolationEstimator.h"

class PhoVal : public edm::EDAnalyzer {
public:
  explicit PhoVal(const edm::ParameterSet&);
  virtual void analyze(const edm::Event&, const edm::EventSetup&);
private:
  TTree* t_; PFIsolationEstimator iso_;
  unsigned int run_, lumi_, nvtx_; unsigned long long event_; float rho_; std::string trig_;
  std::vector<float> pt_, eta_, phi_, e_, sceta_, scraw_, estd_, epho_, er1_, er2_, r9_, sieie_, hoe_, htoe_,
    pfch_, pfne_, pfph_, trk_, ecal_, hcal_, edr_, ept_, eeop_, efbrem_, edist_, edcot_;
  std::vector<int> pix_, veto_, eq_, emiss_, esamesc_;
};

PhoVal::PhoVal(const edm::ParameterSet&) {
  edm::Service<TFileService> fs; t_ = fs->make<TTree>("t", "photon pairs, official tools");
  t_->Branch("run", &run_, "run/i"); t_->Branch("lumi", &lumi_, "lumi/i"); t_->Branch("event", &event_, "event/l");
  t_->Branch("nvtx", &nvtx_, "nvtx/i"); t_->Branch("rho", &rho_, "rho/F"); t_->Branch("trig", &trig_);
#define B(x) t_->Branch(#x, &x##_)
  B(pt); B(eta); B(phi); B(e); B(sceta); B(scraw); B(estd); B(epho); B(er1); B(er2); B(r9); B(sieie); B(hoe); B(htoe);
  B(pfch); B(pfne); B(pfph); B(trk); B(ecal); B(hcal); B(edr); B(ept); B(eeop); B(efbrem); B(edist); B(edcot);
  B(pix); B(veto); B(eq); B(emiss); B(esamesc);
#undef B
  iso_.initializePhotonIsolation(kTRUE); iso_.setConeSize(0.3);
}

void PhoVal::analyze(const edm::Event& ev, const edm::EventSetup&) {
  edm::Handle<reco::PhotonCollection> ph; ev.getByLabel("photons", ph);
  if (!ph.isValid() || ph->size() < 2) return;
  bool keep = false;
  for (size_t i = 0; i < ph->size() && !keep; ++i) for (size_t j = i + 1; j < ph->size(); ++j) {
    const reco::Photon &a = (*ph)[i], &b = (*ph)[j];
    if (std::max(a.pt(), b.pt()) < 25. || std::min(a.pt(), b.pt()) < 20.) continue;
    if ((a.p4() + b.p4()).mass() > 85.) { keep = true; break; }
  }
  if (!keep) return;
  edm::Handle<reco::GsfElectronCollection> el; ev.getByLabel("gsfElectrons", el);
  edm::Handle<reco::ConversionCollection> cv; ev.getByLabel("allConversions", cv);
  edm::Handle<reco::BeamSpot> bs; ev.getByLabel("offlineBeamSpot", bs);
  edm::Handle<reco::VertexCollection> vx; ev.getByLabel("offlinePrimaryVertices", vx);
  edm::Handle<reco::PFCandidateCollection> pf; ev.getByLabel("particleFlow", pf);
  edm::Handle<double> rho; ev.getByLabel(edm::InputTag("kt6PFJets", "rho"), rho);
  edm::Handle<edm::TriggerResults> tr; ev.getByLabel(edm::InputTag("TriggerResults", "", "HLT"), tr);
  run_ = ev.id().run(); lumi_ = ev.luminosityBlock(); event_ = ev.id().event();
  nvtx_ = vx.isValid() ? vx->size() : 0; rho_ = rho.isValid() ? *rho : -1.;
  trig_.clear();
  if (tr.isValid()) { const edm::TriggerNames& n = ev.triggerNames(*tr);
    for (unsigned i = 0; i < n.size(); ++i) if (tr->accept(i)) { const std::string& s = n.triggerName(i);
      if (s.find("hoton") != std::string::npos || s.find("Ele") != std::string::npos) { trig_ += s; trig_ += ";"; } } }
#define C(x) x##_.clear()
  C(pt); C(eta); C(phi); C(e); C(sceta); C(scraw); C(estd); C(epho); C(er1); C(er2); C(r9); C(sieie); C(hoe); C(htoe);
  C(pfch); C(pfne); C(pfph); C(trk); C(ecal); C(hcal); C(edr); C(ept); C(eeop); C(efbrem); C(edist); C(edcot);
  C(pix); C(veto); C(eq); C(emiss); C(esamesc);
#undef C
  for (size_t i = 0; i < ph->size(); ++i) {
    const reco::Photon& p = (*ph)[i]; if (p.pt() < 20.) continue;
    pt_.push_back(p.pt()); eta_.push_back(p.eta()); phi_.push_back(p.phi()); e_.push_back(p.energy());
    sceta_.push_back(p.superCluster()->eta()); scraw_.push_back(p.superCluster()->rawEnergy());
    estd_.push_back(p.getCorrectedEnergy(reco::Photon::ecal_standard)); epho_.push_back(p.getCorrectedEnergy(reco::Photon::ecal_photons));
    er1_.push_back(p.getCorrectedEnergy(reco::Photon::regression1)); er2_.push_back(p.getCorrectedEnergy(reco::Photon::regression2));
    r9_.push_back(p.r9()); sieie_.push_back(p.sigmaIetaIeta()); hoe_.push_back(p.hadronicOverEm()); htoe_.push_back(p.hadTowOverEm());
    pix_.push_back(p.hasPixelSeed());
    int v = -1;
    if (el.isValid() && cv.isValid() && bs.isValid()) v = !ConversionTools::hasMatchedPromptElectron(p.superCluster(), el, cv, bs->position());
    veto_.push_back(v);
    float ch = -1, ne = -1, pp = -1;
    if (pf.isValid() && vx.isValid() && vx->size() > 0) { reco::VertexRef v0(vx, 0); iso_.fGetIsolation(&p, pf.product(), v0, vx);
      ch = iso_.getIsolationCharged(); ne = iso_.getIsolationNeutral(); pp = iso_.getIsolationPhoton(); }
    pfch_.push_back(ch); pfne_.push_back(ne); pfph_.push_back(pp);
    trk_.push_back(p.trkSumPtHollowConeDR04()); ecal_.push_back(p.ecalRecHitSumEtConeDR04()); hcal_.push_back(p.hcalTowerSumEtConeDR04());
    float bdr = 99, bpt = -1, beop = -1, bfb = -9, bdist = -99, bdcot = -99; int bq = 0, bmiss = -1, bsame = 0;
    if (el.isValid()) for (size_t k = 0; k < el->size(); ++k) { const reco::GsfElectron& g = (*el)[k];
      float dr = reco::deltaR(g.eta(), g.phi(), p.eta(), p.phi());
      if (dr < bdr) { bdr = dr; bpt = g.pt(); beop = g.eSuperClusterOverP(); bfb = g.fbrem(); bdist = g.convDist(); bdcot = g.convDcot();
        bq = g.charge(); bmiss = g.gsfTrack()->trackerExpectedHitsInner().numberOfHits(); bsame = (g.superCluster() == p.superCluster()); } }
    edr_.push_back(bdr); ept_.push_back(bpt); eeop_.push_back(beop); efbrem_.push_back(bfb); edist_.push_back(bdist); edcot_.push_back(bdcot);
    eq_.push_back(bq); emiss_.push_back(bmiss); esamesc_.push_back(bsame);
  }
  t_->Fill();
}
DEFINE_FWK_MODULE(PhoVal);
