#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "DataFormats/HcalDigi/interface/HcalDigiCollections.h"
#include "DataFormats/HcalDigi/interface/QIE10DataFrame.h"
#include "DataFormats/HcalDetId/interface/HcalDetId.h"
#include "DataFormats/HcalRecHit/interface/HcalRecHitCollections.h"

#include <iostream>
#include <map>

class HcalDigiDumper : public edm::one::EDAnalyzer<> {
public:
    explicit HcalDigiDumper(const edm::ParameterSet& iConfig)
        : hfDigiToken_(consumes<QIE10DigiCollection>(iConfig.getParameter<edm::InputTag>("hfDigiSrc"))),
          hfRecHitToken_(consumes<HFRecHitCollection>(iConfig.getParameter<edm::InputTag>("hfRecHitSrc"))),
          maxEvents_(iConfig.getParameter<int>("maxEvents")),
          maxChannels_(iConfig.getParameter<int>("maxChannels")),
          nEvents_(0) {}

    void analyze(const edm::Event& iEvent, const edm::EventSetup&) override {
        if (nEvents_ >= maxEvents_) return;
        nEvents_++;

        edm::Handle<QIE10DigiCollection> hfDigis;
        iEvent.getByToken(hfDigiToken_, hfDigis);

        edm::Handle<HFRecHitCollection> hfRecHits;
        iEvent.getByToken(hfRecHitToken_, hfRecHits);

        std::cout << "\n=== Event " << iEvent.id().event()
                  << " Run " << iEvent.id().run() << " ===" << std::endl;

        if (!hfDigis.isValid()) {
            std::cout << "  hfDigis INVALID" << std::endl;
            return;
        }

        // Count total digis vs HF digis
        int nAll = 0, nHF = 0;
        for (const auto& df : *hfDigis) {
            nAll++;
            HcalDetId hid(df.id());
            if (hid.subdet() == HcalForward) nHF++;
        }
        std::cout << "  Total QIE10 digis: " << nAll << "  HF digis: " << nHF << std::endl;
        std::cout << "  HFRecHits: " << (hfRecHits.isValid() ? (int)hfRecHits->size() : -1) << std::endl;

        // Summarise TS count and flavor distribution across all HF digis
        std::map<int,int> flavorCount, ntsCount;
        int nTDC63 = 0, nTDCvalid = 0, nLinkErr = 0;
        for (const auto& df : *hfDigis) {
            HcalDetId hid(df.id());
            if (hid.subdet() != HcalForward) continue;
            QIE10DataFrame digi(df);
            flavorCount[digi.flavor()]++;
            ntsCount[digi.samples()]++;
            if (digi.linkError()) nLinkErr++;
            for (int ts = 0; ts < digi.samples(); ts++) {
                if (digi[ts].le_tdc() == 63) nTDC63++;
                else nTDCvalid++;
            }
        }

        std::cout << "  HF flavor dist: ";
        for (auto& [f,c] : flavorCount) std::cout << "flavor" << f << "=" << c << " ";
        std::cout << std::endl;
        std::cout << "  HF nTS dist:    ";
        for (auto& [n,c] : ntsCount) std::cout << n << "TS=" << c << " ";
        std::cout << std::endl;
        std::cout << "  TDC le: valid=" << nTDCvalid << " no-edge(63)=" << nTDC63 << std::endl;
        std::cout << "  Link errors: " << nLinkErr << std::endl;

        // Dump first maxChannels_ HF digis in full
        int nCh = 0;
        for (const auto& df : *hfDigis) {
            HcalDetId hid(df.id());
            if (hid.subdet() != HcalForward) continue;
            if (nCh >= maxChannels_) break;
            QIE10DataFrame digi(df);

            std::cout << "  [" << nCh << "] ieta=" << hid.ieta()
                      << " iphi=" << hid.iphi()
                      << " depth=" << hid.depth()
                      << " flavor=" << digi.flavor()
                      << " nTS=" << digi.samples()
                      << " presamples=" << digi.presamples()
                      << " linkErr=" << digi.linkError()
                      << " zsMarkPass=" << digi.zsMarkAndPass()
                      << std::endl;

            for (int ts = 0; ts < digi.samples(); ts++) {
                std::cout << "      TS" << ts
                          << " adc=" << digi[ts].adc()
                          << " le_tdc=" << digi[ts].le_tdc()
                          << " te_tdc=" << digi[ts].te_tdc()
                          << " soi=" << digi[ts].soi()
                          << " ok=" << digi[ts].ok()
                          << " capid=" << digi[ts].capid()
                          << std::endl;
            }

            // Also print corresponding RecHit if any
            if (hfRecHits.isValid()) {
                for (const auto& rh : *hfRecHits) {
                    if (rh.id().rawId() == df.id()) {
                        std::cout << "      -> RecHit energy=" << rh.energy()
                                  << " time=" << rh.time()
                                  << " flags=0x" << std::hex << rh.flags() << std::dec
                                  << std::endl;
                        break;
                    }
                }
            }
            nCh++;
        }
    }

private:
    edm::EDGetTokenT<QIE10DigiCollection>  hfDigiToken_;
    edm::EDGetTokenT<HFRecHitCollection>   hfRecHitToken_;
    int maxEvents_;
    int maxChannels_;
    int nEvents_;
};

DEFINE_FWK_MODULE(HcalDigiDumper);
