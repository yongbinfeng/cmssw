#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"

#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"

#include "FWCore/Framework/interface/makeRefToBaseProdFrom.h"

#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/StreamID.h"

#include "DataFormats/BTauReco/interface/JetTag.h"

#include "DataFormats/BTauReco/interface/DeepBoostedJetTagInfo.h"

#include "PhysicsTools/ONNXRuntime/interface/ONNXRuntime.h"

#include "RecoBTag/FeatureTools/interface/deep_helpers.h"

#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <nlohmann/json.hpp>

using namespace cms::Ort;
using namespace btagbtvdeep;

class BoostedJetONNXJetTagsProducer : public edm::stream::EDProducer<edm::GlobalCache<ONNXRuntime>> {
public:
  explicit BoostedJetONNXJetTagsProducer(const edm::ParameterSet &, const ONNXRuntime *);
  ~BoostedJetONNXJetTagsProducer() override;

  static void fillDescriptions(edm::ConfigurationDescriptions &);

  static std::unique_ptr<ONNXRuntime> initializeGlobalCache(const edm::ParameterSet &);
  static void globalEndJob(const ONNXRuntime *);

private:
  typedef std::vector<reco::DeepBoostedJetTagInfo> TagInfoCollection;
  typedef reco::JetTagCollection JetTagCollection;

  void produce(edm::Event &, const edm::EventSetup &) override;

  //void make_inputs(const reco::DeepBoostedJetTagInfo &taginfo, const unsigned int maxParticles, const unsigned int maxVertices);
  void make_inputs(const std::vector<reco::DeepBoostedJetTagInfo>* tag_info, const unsigned int maxParticles, const unsigned int maxVertices);

  const edm::EDGetTokenT<TagInfoCollection> src_;
  std::vector<std::string> flav_names_;             // names of the output scores
  std::vector<std::string> input_names_;            // names of each input group - the ordering is important!
  std::vector<std::vector<int64_t>> input_shapes_;  // shapes of each input group (-1 for dynamic axis)
  std::vector<unsigned> input_sizes_;               // total length of each input vector
  std::unordered_map<std::string, PreprocessParams> prep_info_map_;  // preprocessing info for each input group

  FloatArrays data_;

  bool debug_ = false;
  constexpr static unsigned numParticleGroups_ = 3;
};

BoostedJetONNXJetTagsProducer::BoostedJetONNXJetTagsProducer(const edm::ParameterSet &iConfig, const ONNXRuntime *cache)
    : src_(consumes<TagInfoCollection>(iConfig.getParameter<edm::InputTag>("src"))),
      flav_names_(iConfig.getParameter<std::vector<std::string>>("flav_names")),
      debug_(iConfig.getUntrackedParameter<bool>("debugMode", false)) {
  ParticleNetConstructor(iConfig, true, input_names_, prep_info_map_, input_shapes_, input_sizes_, &data_);

  debug_ = false;

  //std::cout << "start the constructor " << " debug " << debug_ << std::endl;

  if (debug_) {
    for (unsigned i = 0; i < input_names_.size(); ++i) {
      const auto &group_name = input_names_.at(i);
      if (!input_shapes_.empty()) {
        std::cout << group_name << "\nshapes: ";
        for (const auto &x : input_shapes_.at(i)) {
          std::cout << x << ", ";
        }
      }
      std::cout << "\nvariables: ";
      for (const auto &x : prep_info_map_.at(group_name).var_names) {
        std::cout << x << ", ";
      }
      std::cout << "\n";
    }
    std::cout << "flav_names: ";
    for (const auto &flav_name : flav_names_) {
      std::cout << flav_name << ", ";
    }
    std::cout << "\n";
  }

  // get output names from flav_names
  //std::cout << "get the flav names " << std::endl;
  for (const auto &flav_name : flav_names_) {
    produces<JetTagCollection>(flav_name);
  }
}

BoostedJetONNXJetTagsProducer::~BoostedJetONNXJetTagsProducer() {}

void BoostedJetONNXJetTagsProducer::fillDescriptions(edm::ConfigurationDescriptions &descriptions) {
  // pfDeepBoostedJetTags
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("src", edm::InputTag("pfDeepBoostedJetTagInfos"));
  desc.add<std::string>("preprocess_json", "");
  // `preprocessParams` is deprecated -- use the preprocessing json file instead
  edm::ParameterSetDescription preprocessParams;
  preprocessParams.setAllowAnything();
  preprocessParams.setComment("`preprocessParams` is deprecated, please use `preprocess_json` instead.");
  desc.addOptional<edm::ParameterSetDescription>("preprocessParams", preprocessParams);
  desc.add<edm::FileInPath>("model_path",
                            edm::FileInPath("RecoBTag/Combined/data/DeepBoostedJet/V02/full/resnet.onnx"));
  desc.add<std::vector<std::string>>("flav_names",
                                     std::vector<std::string>{
                                         "probTbcq",
                                         "probTbqq",
                                         "probTbc",
                                         "probTbq",
                                         "probWcq",
                                         "probWqq",
                                         "probZbb",
                                         "probZcc",
                                         "probZqq",
                                         "probHbb",
                                         "probHcc",
                                         "probHqqqq",
                                         "probQCDbb",
                                         "probQCDcc",
                                         "probQCDb",
                                         "probQCDc",
                                         "probQCDothers",
                                     });
  desc.addOptionalUntracked<bool>("debugMode", true);

  descriptions.addWithDefaultLabel(desc);
}

std::unique_ptr<ONNXRuntime> BoostedJetONNXJetTagsProducer::initializeGlobalCache(const edm::ParameterSet &iConfig) {
  return std::make_unique<ONNXRuntime>(iConfig.getParameter<edm::FileInPath>("model_path").fullPath());
}

void BoostedJetONNXJetTagsProducer::globalEndJob(const ONNXRuntime *cache) {}

void BoostedJetONNXJetTagsProducer::produce(edm::Event &iEvent, const edm::EventSetup &iSetup) {
  edm::Handle<TagInfoCollection> tag_infos;
  iEvent.getByToken(src_, tag_infos);

  // initialize output collection
  std::vector<std::unique_ptr<JetTagCollection>> output_tags;
  if (!tag_infos->empty()) {
    auto jet_ref = tag_infos->begin()->jet();
    auto ref2prod = edm::makeRefToBaseProdFrom(jet_ref, iEvent);
    for (std::size_t i = 0; i < flav_names_.size(); i++) {
      output_tags.emplace_back(std::make_unique<JetTagCollection>(ref2prod));
    }
  } else {
    for (std::size_t i = 0; i < flav_names_.size(); i++) {
      output_tags.emplace_back(std::make_unique<JetTagCollection>());
    }
  }

  unsigned int maxParticles = 0;
  unsigned int maxVertices = 0;
  for (unsigned jet_n = 0; jet_n < tag_infos->size(); ++jet_n) {
    maxParticles = std::max(maxParticles,
                            static_cast<unsigned int>(((*tag_infos)[jet_n]).features().get("pfcand_etarel").size()));
    maxVertices =
        std::max(maxVertices, static_cast<unsigned int>(((*tag_infos)[jet_n]).features().get("sv_etarel").size()));
  }

  //std::vector<std::vector<float>> outputs(tag_infos->size(), std::vector<float>(flav_names_.size(), 0)); // batch_size (njets) x flavs
  std::vector<float> outputs(flav_names_.size() * tag_infos->size(), 0);  // init as all zeros

  //std::cout << "tag infos size " << tag_infos->size() << std::endl; 
  if (tag_infos->size()) {
    //std::cout << "start making inputs" << std::endl;
    make_inputs(tag_infos.product(), maxParticles, maxVertices);
    // data_ should be in the format of input_names_ x (batch x ndims)
    //std::cout << "data sizes " << data_.size() << std::endl;
    //std::cout << "input_shapes_ " << input_shapes_.size() << std::endl;
    //std::cout << "input_names_ " << input_names_.size() << std::endl;
    if(!input_shapes_.empty()) {
        outputs = globalCache()->run(input_names_, data_, input_shapes_)[0];
    } else {
        // fixed shape, manually set the batch size
        outputs = globalCache()->run(input_names_, data_, input_shapes_, {}, tag_infos->size())[0]; 
    }
  }

  //assert(outputs.size() == tag_infos->size());

  /*
  for (unsigned jet_n = 0; jet_n < tag_infos->size(); ++jet_n) {
    const auto &taginfo = (*tag_infos)[jet_n];
    std::vector<float> outputs(flav_names_.size(), 0);  // init as all zeros

    if (!taginfo.features().empty()) {
      // convert inputs
      make_inputs(taginfo, maxParticles, maxVertices);
      // run prediction and get outputs
      auto outputs_test = globalCache()->run(input_names_, data_, input_shapes_);
      std::cout << "outputs_test shape " << outputs_test.size() << std::endl;
      outputs = globalCache()->run(input_names_, data_, input_shapes_)[0];
      std::cout << "outputs shape " << outputs.size() << std::endl;
      std::cout << "flav names shape " << flav_names_.size() << std::endl;
      assert(outputs.size() == flav_names_.size());
    }
  }
  */

  //std::cout << "start assigning flavors " << std::endl;
  //std::cout << "outputs size " << outputs.size() << std::endl;

  // clean the zero-content jets, set outputs to zero
  unsigned nflavors = flav_names_.size();
  for (unsigned jet_n = 0; jet_n < tag_infos->size(); ++jet_n) {
    const auto &taginfo = (*tag_infos)[jet_n];
    if (taginfo.features().empty()) {
        for (unsigned flav_n = 0; flav_n < flav_names_.size(); flav_n++) {
            outputs[jet_n * nflavors + flav_n] = 0;
        }
    }
  }

  for (unsigned jet_n = 0; jet_n < tag_infos->size(); ++jet_n) {
    const auto &jet_ref = tag_infos->at(jet_n).jet();
    for (unsigned flav_n = 0; flav_n < flav_names_.size(); flav_n++) {
      (*(output_tags[flav_n]))[jet_ref] = outputs[jet_n * nflavors + flav_n];
      //std::cout << "jet " << jet_n << " flav " << flav_n << " tag " << (*(output_tags[flav_n]))[jet_ref] << std::endl;
    }
  }

  //std::cout << "done" << std::endl;

  if (debug_) {
    std::cout << "=== " << iEvent.id().run() << ":" << iEvent.id().luminosityBlock() << ":" << iEvent.id().event()
              << " ===" << std::endl;
    for (unsigned jet_n = 0; jet_n < tag_infos->size(); ++jet_n) {
      const auto &jet_ref = tag_infos->at(jet_n).jet();
      std::cout << " - Jet #" << jet_n << ", pt=" << jet_ref->pt() << ", eta=" << jet_ref->eta()
                << ", phi=" << jet_ref->phi() << std::endl;
      for (std::size_t flav_n = 0; flav_n < flav_names_.size(); ++flav_n) {
        std::cout << "    " << flav_names_.at(flav_n) << " = " << (*(output_tags.at(flav_n)))[jet_ref] << std::endl;
      }
    }
  }

  // put into the event
  //std::cout << "put this into event " << std::endl;
  for (std::size_t flav_n = 0; flav_n < flav_names_.size(); ++flav_n) {
    iEvent.put(std::move(output_tags[flav_n]), flav_names_[flav_n]);
  }
  //std::cout << "done " << std::endl;
}

void BoostedJetONNXJetTagsProducer::make_inputs(const std::vector<reco::DeepBoostedJetTagInfo>* tag_infos, const unsigned int maxParticles, const unsigned int maxVertices) {
  //std::cout << "start make inputs: maxParticles " << maxParticles << " vertices " << maxVertices << std::endl;
  unsigned target;
  for (unsigned igroup = 0; igroup < input_names_.size(); ++igroup) {
    //std::cout << "igroup " << igroup << std::endl;
    if (igroup < numParticleGroups_) {
      target = maxParticles;
    } else {
      target = maxVertices;
    }
    //std::cout << "input_names " << input_names_.size() << std::endl;
    const auto &group_name = input_names_[igroup];
    //std::cout << "fine " << std::endl;
    //std::cout << "prep_info_map_ size " << prep_info_map_.size() << std::endl;
    const auto &prep_params = prep_info_map_.at(group_name);
    //std::cout << "fine prep " << std::endl;
    //std::cout << "data size " << data_.size() << std::endl;
    auto &group_values = data_[igroup];
    //std::cout << "input_shapes_  size " << input_shapes_.size() << std::endl;
    group_values.clear();
    //std::cout << "fine clear" << std::endl;
    //group_values.resize(input_sizes_[igroup]);
    //std::cout << "target " << target << " prep_params.min_length " << prep_params.min_length << " max " << prep_params.max_length << " group values size " << group_values.size() << std::endl;
    target = std::clamp(target, prep_params.min_length, prep_params.max_length);
    if (!input_shapes_.empty()) {
        group_values.resize(target * tag_infos->size() * input_shapes_[igroup][1]); // shape is njets (batch) x nparticles/vertices x nfeatures
    } else {
        group_values.resize(target * tag_infos->size() * prep_params.var_names.size());
    }
    // first reset group_values to 0
    std::fill(group_values.begin(), group_values.end(), 0);

    //std::cout << "fine here" << std::endl;

    unsigned curr_pos = 0;
    for (unsigned jet_n = 0; jet_n < tag_infos->size(); ++jet_n) {
        const auto &taginfo = (*tag_infos)[jet_n];
        // transform/pad
        for (unsigned i = 0; i < prep_params.var_names.size(); ++i) {
          const auto &varname = prep_params.var_names[i];
          //std::cout << "is empty ? " << taginfo.features().empty() << std::endl;
          const auto &raw_value = taginfo.features().get(varname);
          const auto &info = prep_params.info(varname);

          int insize = center_norm_pad_halfRaggedDirect(raw_value,
                                                  info.center,
                                                  info.norm_factor,
                                                  target,
                                                  group_values,
                                                  curr_pos,
                                                  info.pad,
                                                  info.replace_inf_value,
                                                  info.lower_bound,
                                                  info.upper_bound);
          curr_pos += insize;
          if (i == 0 && (!input_shapes_.empty())) {
            input_shapes_[igroup][0] = tag_infos->size();
            input_shapes_[igroup][2] = insize;
          }

          if (debug_) {
            std::cout << " -- var=" << varname << ", center=" << info.center << ", scale=" << info.norm_factor
                      << ", replace=" << info.replace_inf_value << ", pad=" << info.pad << " size " << input_shapes_[igroup][2] << std::endl;
            for (unsigned i = curr_pos - insize; i < curr_pos; i++) {
            }
            std::cout << std::endl;
          }
        }
        //group_values.resize(curr_pos);
    }
    //std::cout << "group name " << group_name << " group values size " << group_values.size() << " n jet " << tag_infos->size() << " target " << target << std::endl;
  }
}

//define this as a plug-in
DEFINE_FWK_MODULE(BoostedJetONNXJetTagsProducer);
