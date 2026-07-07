import FWCore.ParameterSet.Config as cms
from Configuration.Eras.Era_Run3_cff import Run3

process = cms.Process('DUMP', Run3)

process.load('Configuration.StandardSequences.Services_cff')
process.load('Configuration.StandardSequences.GeometryRecoDB_cff')
process.load('Configuration.StandardSequences.MagneticField_cff')
process.load('Configuration.StandardSequences.RawToDigi_Data_cff')
process.load('Configuration.StandardSequences.Reconstruction_Data_cff')
process.load('Configuration.StandardSequences.FrontierConditions_GlobalTag_cff')
process.load('FWCore.MessageService.MessageLogger_cfi')

process.MessageLogger.cerr.FwkReport.reportEvery = 999999

process.maxEvents = cms.untracked.PSet(input = cms.untracked.int32(3))

process.source = cms.Source("PoolSource",
    fileNames = cms.untracked.vstring(
        'file:/eos/home-y/yofeng/HF/raw_data/c97b57a0-8e11-4649-abc3-80c420d71698.root',
    )
)

from Configuration.AlCa.GlobalTag import GlobalTag
process.GlobalTag = GlobalTag(process.GlobalTag,
    '160X_dataRun3_Prompt_Candidate_2026_05_15_12_31_01', '')

process.hcalDigiDumper = cms.EDAnalyzer("HcalDigiDumper",
    hfDigiSrc   = cms.InputTag("hcalDigis"),
    hfRecHitSrc = cms.InputTag("hfreco"),
    maxEvents   = cms.int32(3),
    maxChannels = cms.int32(5),
)

process.raw2digi_step    = cms.Path(process.RawToDigi)
process.reconstruction_step = cms.Path(process.reconstruction)
process.dump_step        = cms.Path(process.hcalDigiDumper)

process.schedule = cms.Schedule(
    process.raw2digi_step,
    process.reconstruction_step,
    process.dump_step,
)
