#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"

// CMS Data Formats
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/SiPixelCluster/interface/SiPixelCluster.h"
#include "DataFormats/SiStripCluster/interface/SiStripCluster.h"

class CollectionSizeProducer : public edm::global::EDProducer<> {
public:
  explicit CollectionSizeProducer(const edm::ParameterSet& iConfig)
      : tracksToken_(consumes<reco::TrackCollection>(edm::InputTag("generalTracks"))),
        pixelClustersToken_(consumes<edmNew::DetSetVector<SiPixelCluster>>(edm::InputTag("siPixelClusters"))),
        stripClustersToken_(consumes<edmNew::DetSetVector<SiStripCluster>>(edm::InputTag("siStripClusters"))) {
    produces<int>("nGeneralTracks");
    produces<int>("nSiPixelClusters");
    produces<int>("nSiStripClusters");
    produces<int>("nHighPurityTracks");
    produces<int>("nInitialStepTracks");
    produces<int>("nLateStepTracks");
  }

  void produce(edm::StreamID, edm::Event& iEvent, const edm::EventSetup& iSetup) const override {
    // 1. Count generalTracks
    edm::Handle<reco::TrackCollection> tracks;
    iEvent.getByToken(tracksToken_, tracks);

    int nTracks = 0;
    int nHighPurityTracks = 0;
    int nInitialStepTracks = 0;
    int nLateStepTracks = 0;

    if (tracks.isValid()) {
      nTracks = tracks->size();
      for (const auto& track : *tracks) {
        // Quality
        if (track.quality(reco::TrackBase::highPurity))
          nHighPurityTracks++;

        // Track Algorithm Iteration
        // initialStep = 4. Iterations > 7 are the highly combinatorial later steps
        if (track.algo() == reco::TrackBase::initialStep)
          nInitialStepTracks++;
        if (track.algo() > reco::TrackBase::mixedTripletStep)
          nLateStepTracks++;
      }
    }

    // 2. Count siPixelClusters
    edm::Handle<edmNew::DetSetVector<SiPixelCluster>> pixelClusters;
    iEvent.getByToken(pixelClustersToken_, pixelClusters);
    // CRITICAL: dataSize() gives total clusters. size() gives number of hit modules.
    int nPixelClusters = pixelClusters.isValid() ? pixelClusters->dataSize() : 0;

    // 3. Count siStripClusters
    edm::Handle<edmNew::DetSetVector<SiStripCluster>> stripClusters;
    iEvent.getByToken(stripClustersToken_, stripClusters);
    // CRITICAL: Must use dataSize() here as well
    int nStripClusters = stripClusters.isValid() ? stripClusters->dataSize() : 0;

    // Put the integers into the event
    iEvent.put(std::make_unique<int>(nTracks), "nGeneralTracks");
    iEvent.put(std::make_unique<int>(nHighPurityTracks), "nHighPurityTracks");
    iEvent.put(std::make_unique<int>(nInitialStepTracks), "nInitialStepTracks");
    iEvent.put(std::make_unique<int>(nLateStepTracks), "nLateStepTracks");
    iEvent.put(std::make_unique<int>(nPixelClusters), "nSiPixelClusters");
    iEvent.put(std::make_unique<int>(nStripClusters), "nSiStripClusters");
  }

private:
  edm::EDGetTokenT<reco::TrackCollection> tracksToken_;
  edm::EDGetTokenT<edmNew::DetSetVector<SiPixelCluster>> pixelClustersToken_;
  edm::EDGetTokenT<edmNew::DetSetVector<SiStripCluster>> stripClustersToken_;
};

#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(CollectionSizeProducer);
