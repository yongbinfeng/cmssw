// SimplePFCandidateFlatTableProducer is already registered in CMSSW_16 via
// SimpleFlatTableProducerPlugins.cc — only register the CaloTower producer here.
#include "PhysicsTools/NanoAOD/interface/SimpleFlatTableProducer.h"

#include "DataFormats/CaloTowers/interface/CaloTower.h"
typedef SimpleFlatTableProducer<CaloTower> SimpleCaloTowerFlatTableProducer;

#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(SimpleCaloTowerFlatTableProducer);
