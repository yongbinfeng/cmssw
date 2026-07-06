#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Framework/interface/MakerMacros.h"

#include "DataFormats/NanoAOD/interface/FlatTable.h"
#include "DataFormats/CaloTowers/interface/CaloTowerCollection.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidateFwd.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/HepMCCandidate/interface/GenParticle.h"
#include "DataFormats/HepMCCandidate/interface/GenParticleFwd.h"
#include "DataFormats/HcalRecHit/interface/HcalRecHitCollections.h"
#include "Geometry/CaloGeometry/interface/CaloGeometry.h"
#include "Geometry/CaloGeometry/interface/CaloCellGeometry.h"
#include "Geometry/Records/interface/CaloGeometryRecord.h"

#include <cmath>

class HFSumTableProducer : public edm::global::EDProducer<> {
public:
    explicit HFSumTableProducer(const edm::ParameterSet& iConfig)
        : towerToken_(consumes<CaloTowerCollection>(iConfig.getParameter<edm::InputTag>("towerSrc"))),
          pfToken_(consumes<reco::PFCandidateCollection>(iConfig.getParameter<edm::InputTag>("pfSrc"))),
          genToken_(mayConsume<reco::GenParticleCollection>(iConfig.getParameter<edm::InputTag>("genSrc"))),
          hfRecHitToken_(consumes<HFRecHitCollection>(iConfig.getParameter<edm::InputTag>("hfRecHitSrc"))),
          geometryToken_(esConsumes<CaloGeometry, CaloGeometryRecord>()),
          etaCut_(iConfig.getParameter<double>("etaCut")) {
        produces<nanoaod::FlatTable>("HFSum");
    }

    void produce(edm::StreamID, edm::Event& iEvent, const edm::EventSetup& iSetup) const override {

        auto towers = iEvent.getHandle(towerToken_);
        double tower_p_sumx = 0, tower_p_sumy = 0;
        double tower_m_sumx = 0, tower_m_sumy = 0;
        for (const auto& t : *towers) {
            double eta = t.eta();
            if (eta > etaCut_) {
                tower_p_sumx += t.pt() * std::cos(t.phi());
                tower_p_sumy += t.pt() * std::sin(t.phi());
            } else if (eta < -etaCut_) {
                tower_m_sumx += t.pt() * std::cos(t.phi());
                tower_m_sumy += t.pt() * std::sin(t.phi());
            }
        }

        auto pfCands = iEvent.getHandle(pfToken_);
        double pf_p_sumx = 0, pf_p_sumy = 0;
        double pf_m_sumx = 0, pf_m_sumy = 0;
        for (const auto& c : *pfCands) {
            double eta = c.eta();
            if (eta > etaCut_) {
                pf_p_sumx += c.pt() * std::cos(c.phi());
                pf_p_sumy += c.pt() * std::sin(c.phi());
            } else if (eta < -etaCut_) {
                pf_m_sumx += c.pt() * std::cos(c.phi());
                pf_m_sumy += c.pt() * std::sin(c.phi());
            }
        }

        auto genParts = iEvent.getHandle(genToken_);
        double gen_p_sumx = 0, gen_p_sumy = 0;
        double gen_m_sumx = 0, gen_m_sumy = 0;
        if (genParts.isValid()) {
            for (const auto& g : *genParts) {
                if (g.status() != 1) continue;
                int aid = std::abs(g.pdgId());
                if (aid == 12 || aid == 14 || aid == 16) continue;
                double eta = g.eta();
                if (eta > etaCut_) {
                    gen_p_sumx += g.pt() * std::cos(g.phi());
                    gen_p_sumy += g.pt() * std::sin(g.phi());
                } else if (eta < -etaCut_) {
                    gen_m_sumx += g.pt() * std::cos(g.phi());
                    gen_m_sumy += g.pt() * std::sin(g.phi());
                }
            }
        }

        const auto& geometry = iSetup.getData(geometryToken_);
        auto hfRecHits = iEvent.getHandle(hfRecHitToken_);
        double rechit_p_sumx = 0, rechit_p_sumy = 0;
        double rechit_m_sumx = 0, rechit_m_sumy = 0;
        for (const auto& rh : *hfRecHits) {
            if (rh.energy() <= 0) continue;
            auto cell = geometry.getGeometry(rh.id());
            if (!cell) continue;
            const GlobalPoint& pos = cell->getPosition();
            double eta = pos.eta();
            double pt  = rh.energy() / std::cosh(eta);
            double phi = pos.phi();
            if (eta > etaCut_) {
                rechit_p_sumx += pt * std::cos(phi);
                rechit_p_sumy += pt * std::sin(phi);
            } else if (eta < -etaCut_) {
                rechit_m_sumx += pt * std::cos(phi);
                rechit_m_sumy += pt * std::sin(phi);
            }
        }

        auto sumTable = std::make_unique<nanoaod::FlatTable>(1, "HFSum", true);
        sumTable->addColumnValue<float>("caloTowerPlusPt",   std::hypot(tower_p_sumx, tower_p_sumy), "vector sum pt of CaloTowers with eta>3");
        sumTable->addColumnValue<float>("caloTowerPlusPhi",  std::atan2(tower_p_sumy, tower_p_sumx), "vector sum phi of CaloTowers with eta>3");
        sumTable->addColumnValue<float>("caloTowerMinusPt",  std::hypot(tower_m_sumx, tower_m_sumy), "vector sum pt of CaloTowers with eta<-3");
        sumTable->addColumnValue<float>("caloTowerMinusPhi", std::atan2(tower_m_sumy, tower_m_sumx), "vector sum phi of CaloTowers with eta<-3");
        sumTable->addColumnValue<float>("pfCandPlusPt",      std::hypot(pf_p_sumx, pf_p_sumy),       "vector sum pt of PF candidates with eta>3");
        sumTable->addColumnValue<float>("pfCandPlusPhi",     std::atan2(pf_p_sumy, pf_p_sumx),       "vector sum phi of PF candidates with eta>3");
        sumTable->addColumnValue<float>("pfCandMinusPt",     std::hypot(pf_m_sumx, pf_m_sumy),       "vector sum pt of PF candidates with eta<-3");
        sumTable->addColumnValue<float>("pfCandMinusPhi",    std::atan2(pf_m_sumy, pf_m_sumx),       "vector sum phi of PF candidates with eta<-3");
        sumTable->addColumnValue<float>("genPartPlusPt",     std::hypot(gen_p_sumx, gen_p_sumy),      "vector sum pt of status-1 gen particles with eta>3");
        sumTable->addColumnValue<float>("genPartPlusPhi",    std::atan2(gen_p_sumy, gen_p_sumx),      "vector sum phi of status-1 gen particles with eta>3");
        sumTable->addColumnValue<float>("genPartMinusPt",    std::hypot(gen_m_sumx, gen_m_sumy),      "vector sum pt of status-1 gen particles with eta<-3");
        sumTable->addColumnValue<float>("genPartMinusPhi",   std::atan2(gen_m_sumy, gen_m_sumx),      "vector sum phi of status-1 gen particles with eta<-3");
        sumTable->addColumnValue<float>("hfRecHitPlusPt",   std::hypot(rechit_p_sumx, rechit_p_sumy), "vector sum pt of HF RecHits with eta>3");
        sumTable->addColumnValue<float>("hfRecHitPlusPhi",  std::atan2(rechit_p_sumy, rechit_p_sumx), "vector sum phi of HF RecHits with eta>3");
        sumTable->addColumnValue<float>("hfRecHitMinusPt",  std::hypot(rechit_m_sumx, rechit_m_sumy), "vector sum pt of HF RecHits with eta<-3");
        sumTable->addColumnValue<float>("hfRecHitMinusPhi", std::atan2(rechit_m_sumy, rechit_m_sumx), "vector sum phi of HF RecHits with eta<-3");
        iEvent.put(std::move(sumTable), "HFSum");
    }

private:
    const edm::EDGetTokenT<CaloTowerCollection>          towerToken_;
    const edm::EDGetTokenT<reco::PFCandidateCollection>  pfToken_;
    const edm::EDGetTokenT<reco::GenParticleCollection>  genToken_;
    const edm::EDGetTokenT<HFRecHitCollection>           hfRecHitToken_;
    const edm::ESGetToken<CaloGeometry, CaloGeometryRecord> geometryToken_;
    const double etaCut_;
};

DEFINE_FWK_MODULE(HFSumTableProducer);
