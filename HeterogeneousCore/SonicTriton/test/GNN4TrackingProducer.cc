#include "HeterogeneousCore/SonicTriton/interface/TritonEDProducer.h"

#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Framework/interface/MakerMacros.h"

#include <sstream>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <cmath>
#include <random>

class GNN4TrackingProducer : public TritonEDProducer<> {
public:
  explicit GNN4TrackingProducer(edm::ParameterSet const& cfg)
      : TritonEDProducer<>(cfg, "GNN4TrackingProducer"),
        batchSize_(cfg.getParameter<int>("batchSize")) {
  }

  void acquire(edm::Event const& iEvent, edm::EventSetup const& iSetup, Input& iInput) override {
    int actualBatchSize = batchSize_;

    client_->setBatchSize(actualBatchSize);

    //set shapes
    auto& input1 = iInput.at("x");
    input1.setShape(0, nnodes);
    auto data1 = input1.allocate<float>();
    auto& vdata1 = (*data1)[0];

    auto& input2 = iInput.at("edge_attr");
    input2.setShape(0, nedges);
    auto data2 = input2.allocate<float>();
    auto& vdata2 = (*data2)[0];

    auto& input3 = iInput.at("edge_index");
    input3.setShape(1, nedges);
    auto data3 = input3.allocate<int>();
    auto& vdata3 = (*data3)[0];

    // fill in vdata
    
    // convert to server format
    input1.toServer(data1);
    input2.toServer(data2);
    input3.toServer(data3);
  }
  void produce(edm::Event& iEvent, edm::EventSetup const& iSetup, Output const& iOutput) override {
    // check the results
    const auto& output1 = iOutput.begin()->second;
    // convert from server format
    const auto& tmp = output1.fromServer<float>();
  }
  ~GNN4TrackingProducer() override = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    TritonClient::fillPSetDescription(desc);
    desc.add<int>("batchSize", 1);
    //to ensure distinct cfi names
    descriptions.addWithDefaultLabel(desc);
  }

private:
  int batchSize_;
};

DEFINE_FWK_MODULE(GNN4TrackingProducer);
