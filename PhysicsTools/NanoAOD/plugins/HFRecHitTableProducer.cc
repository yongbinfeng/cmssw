#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Framework/interface/MakerMacros.h"

#include "DataFormats/NanoAOD/interface/FlatTable.h"
#include "DataFormats/HcalRecHit/interface/HcalRecHitCollections.h"
#include "DataFormats/HcalDigi/interface/HcalDigiCollections.h"
#include "DataFormats/HcalDigi/interface/QIE10DataFrame.h"
#include "DataFormats/HcalDetId/interface/HcalDetId.h"
#include "Geometry/CaloGeometry/interface/CaloGeometry.h"
#include "Geometry/CaloGeometry/interface/CaloCellGeometry.h"
#include "Geometry/Records/interface/CaloGeometryRecord.h"
#include "CalibFormats/HcalObjects/interface/HcalDbService.h"
#include "CalibFormats/HcalObjects/interface/HcalDbRecord.h"
#include "CalibFormats/HcalObjects/interface/HcalCalibrations.h"

#include <unordered_map>

class HFRecHitTableProducer : public edm::global::EDProducer<> {
public:
    explicit HFRecHitTableProducer(const edm::ParameterSet& iConfig)
        : hfRecHitToken_(consumes<HFRecHitCollection>(iConfig.getParameter<edm::InputTag>("hfRecHitSrc"))),
          hfDigiToken_(mayConsume<QIE10DigiCollection>(iConfig.getParameter<edm::InputTag>("hfDigiSrc"))),
          geometryToken_(esConsumes<CaloGeometry, CaloGeometryRecord>()),
          hcalDbToken_(esConsumes<HcalDbService, HcalDbRecord>()) {
        produces<nanoaod::FlatTable>("HFRecHit");
    }

    void produce(edm::StreamID, edm::Event& iEvent, const edm::EventSetup& iSetup) const override {
        const auto& geometry = iSetup.getData(geometryToken_);
        const auto& hcalDb  = iSetup.getData(hcalDbToken_);
        auto hfRecHits = iEvent.getHandle(hfRecHitToken_);

        // Build digi index map.
        // edm::DataFrame is a proxy; the DataFrameContainer iterator returns a
        // const-ref to a mutable frame inside the iterator functor, so storing &df
        // during a range-for gives a dangling pointer after the loop ends.
        // Use index-based access via operator[](i) instead — that returns by value
        // and points stably into the container buffer.
        auto hfDigis = iEvent.getHandle(hfDigiToken_);
        std::unordered_map<uint32_t, int> digiIdxMap;
        if (hfDigis.isValid()) {
            for (int i = 0; i < static_cast<int>(hfDigis->size()); ++i)
                digiIdxMap[(*hfDigis)[i].id()] = i;
        }

        std::vector<int>   rh_ieta, rh_iphi, rh_depth;
        std::vector<float> rh_eta, rh_phi;
        std::vector<float> rh_energy, rh_time;
        std::vector<float> rh_respcorr;
        std::vector<int>   rh_flags;
        std::vector<int>   rh_presamples;
        std::vector<int>   rh_tdc0, rh_tdc1, rh_tdc2, rh_tdc3,
                           rh_tdc4, rh_tdc5, rh_tdc6, rh_tdc7;
        std::vector<float> rh_tdc_time;
        // Trailing-edge TDC per TS: 0-29=valid (time=code*25/30 ns), 30=special, 31=no falling edge, -1=no digi
        std::vector<int>   rh_tetdc0, rh_tetdc1, rh_tetdc2;
        // Time over threshold at SOI: te_tdc_ns - le_tdc_ns; -999 if either invalid
        std::vector<float> rh_tot;

        for (const auto& rh : *hfRecHits) {
            if (rh.energy() < 10.f) continue;
            HcalDetId hid(rh.id());
            rh_ieta  .push_back(hid.ieta());
            rh_iphi  .push_back(hid.iphi());
            rh_depth .push_back(hid.depth());
            rh_energy.push_back(rh.energy());
            rh_time  .push_back(rh.time());
            rh_flags .push_back(static_cast<int>(rh.flags()));
            rh_respcorr.push_back(static_cast<float>(hcalDb.getHcalCalibrations(hid).respcorr()));
            auto cell = geometry.getGeometry(rh.id());
            rh_eta.push_back(cell ? static_cast<float>(cell->getPosition().eta()) : -99.f);
            rh_phi.push_back(cell ? static_cast<float>(cell->getPosition().phi()) : -99.f);

            auto it = digiIdxMap.find(rh.id().rawId());
            if (it != digiIdxMap.end()) {
                const QIE10DataFrame digi((*hfDigis)[it->second]);
                int nts = digi.samples();
                int ps  = digi.presamples();  // SOI index
                rh_presamples.push_back(ps);

                int tdc[8], tetdc[3];
                for (int ts = 0; ts < 8; ++ts)
                    tdc[ts] = (ts < nts) ? digi[ts].le_tdc() : -1;
                for (int ts = 0; ts < 3; ++ts)
                    tetdc[ts] = (ts < nts) ? digi[ts].te_tdc() : -1;

                rh_tdc0.push_back(tdc[0]); rh_tdc1.push_back(tdc[1]);
                rh_tdc2.push_back(tdc[2]); rh_tdc3.push_back(tdc[3]);
                rh_tdc4.push_back(tdc[4]); rh_tdc5.push_back(tdc[5]);
                rh_tdc6.push_back(tdc[6]); rh_tdc7.push_back(tdc[7]);
                rh_tetdc0.push_back(tetdc[0]);
                rh_tetdc1.push_back(tetdc[1]);
                rh_tetdc2.push_back(tetdc[2]);

                // Best timing: search SOI first, then ±1, ±2 neighbours.
                // Valid LE-TDC codes: 0–49 (time = code * 0.5 ns within the 25 ns TS).
                // Codes 50–62 = special (DLL failures etc.), 63 = no rising edge.
                static constexpr int  LE_VALID_MAX = 49;
                static constexpr int  TE_VALID_MAX = 29;  // TE-TDC: 30 valid codes (0-29), 31=no edge
                static constexpr float TE_NS_PER_CODE = 25.f / 30.f;
                float best_time = -999.f;
                const int search_order[] = {0, -1, 1, -2, 2};
                for (int delta : search_order) {
                    int ts = ps + delta;
                    if (ts < 0 || ts >= nts) continue;
                    if (tdc[ts] >= 0 && tdc[ts] <= LE_VALID_MAX) {
                        best_time = static_cast<float>(delta) * 25.f
                                  + static_cast<float>(tdc[ts]) * 0.5f;
                        break;
                    }
                }
                rh_tdc_time.push_back(best_time);

                // Time over threshold at SOI: valid when both LE and TE codes are in range
                float tot = -999.f;
                if (ps < nts && tdc[ps] >= 0 && tdc[ps] <= LE_VALID_MAX
                             && tetdc[ps] >= 0 && tetdc[ps] <= TE_VALID_MAX) {
                    tot = static_cast<float>(tetdc[ps]) * TE_NS_PER_CODE
                        - static_cast<float>(tdc[ps]) * 0.5f;
                }
                rh_tot.push_back(tot);
            } else {
                rh_presamples.push_back(-1);
                rh_tdc0.push_back(-1); rh_tdc1.push_back(-1);
                rh_tdc2.push_back(-1); rh_tdc3.push_back(-1);
                rh_tdc4.push_back(-1); rh_tdc5.push_back(-1);
                rh_tdc6.push_back(-1); rh_tdc7.push_back(-1);
                rh_tdc_time.push_back(-999.f);
                rh_tetdc0.push_back(-1); rh_tetdc1.push_back(-1); rh_tetdc2.push_back(-1);
                rh_tot.push_back(-999.f);
            }
        }

        unsigned nRH = rh_ieta.size();
        auto rhTable = std::make_unique<nanoaod::FlatTable>(nRH, "HFRecHit", false);
        rhTable->addColumn<int>  ("ieta",       rh_ieta,       "HF tower ieta");
        rhTable->addColumn<int>  ("iphi",       rh_iphi,       "HF tower iphi");
        rhTable->addColumn<int>  ("depth",      rh_depth,      "fiber depth (1=long, 2=short)");
        rhTable->addColumn<float>("eta",        rh_eta,        "tower eta from geometry; -99=missing");
        rhTable->addColumn<float>("phi",        rh_phi,        "tower phi [rad] from geometry; -99=missing");
        rhTable->addColumn<float>("energy",     rh_energy,     "RecHit calibrated energy [GeV]; raw_energy = energy / respcorr");
        rhTable->addColumn<float>("respcorr",  rh_respcorr,   "HF response correction factor from conditions DB; raw_energy = energy / respcorr");
        rhTable->addColumn<float>("time",       rh_time,       "RecHit time from upstream reco [ns]; -100=no valid TDC in SOI");
        rhTable->addColumn<int>  ("flags",      rh_flags,      "RecHit quality flags bitmask");
        rhTable->addColumn<int>  ("presamples", rh_presamples, "QIE10 digi presamples (SOI index); -1=no digi");
        // Per-TS leading-edge TDC: 0-49=valid, 50-62=special, 63=no rising edge, -1=no digi
        rhTable->addColumn<int>("tdc0", rh_tdc0, "LE-TDC TS0");
        rhTable->addColumn<int>("tdc1", rh_tdc1, "LE-TDC TS1");
        rhTable->addColumn<int>("tdc2", rh_tdc2, "LE-TDC TS2");
        rhTable->addColumn<int>("tdc3", rh_tdc3, "LE-TDC TS3");
        rhTable->addColumn<int>("tdc4", rh_tdc4, "LE-TDC TS4");
        rhTable->addColumn<int>("tdc5", rh_tdc5, "LE-TDC TS5");
        rhTable->addColumn<int>("tdc6", rh_tdc6, "LE-TDC TS6");
        rhTable->addColumn<int>("tdc7", rh_tdc7, "LE-TDC TS7");
        // t = (ts-presamples)*25 + le_tdc*0.5 ns; -999 = no valid TDC found
        rhTable->addColumn<float>("tdc_time", rh_tdc_time,
            "Best TDC time [ns] rel. to SOI: SOI-first search; (ts-presamples)*25+tdc*0.5; -999=no valid TDC");
        // Per-TS trailing-edge TDC (3 TS only): 0-29=valid (t=code*25/30 ns), 30=special, 31=no falling edge, -1=no digi
        rhTable->addColumn<int>("tetdc0", rh_tetdc0, "TE-TDC TS0");
        rhTable->addColumn<int>("tetdc1", rh_tetdc1, "TE-TDC TS1 (SOI)");
        rhTable->addColumn<int>("tetdc2", rh_tetdc2, "TE-TDC TS2");
        // Time over threshold at SOI: tetdc_soi*(25/30) - letdc_soi*0.5 ns; -999=either TDC invalid
        rhTable->addColumn<float>("tot", rh_tot, "Time over threshold at SOI [ns]; -999=invalid");
        iEvent.put(std::move(rhTable), "HFRecHit");
    }

private:
    const edm::EDGetTokenT<HFRecHitCollection>  hfRecHitToken_;
    const edm::EDGetTokenT<QIE10DigiCollection> hfDigiToken_;
    const edm::ESGetToken<CaloGeometry, CaloGeometryRecord> geometryToken_;
    const edm::ESGetToken<HcalDbService, HcalDbRecord>      hcalDbToken_;
};

DEFINE_FWK_MODULE(HFRecHitTableProducer);
