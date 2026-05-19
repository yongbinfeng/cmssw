import FWCore.ParameterSet.Config as cms

def addCollectionSizes(process):
    process.collectionSizes = cms.EDProducer("CollectionSizeProducer")
    process.collectionSizesTable = cms.EDProducer("GlobalVariablesTableProducer",
        variables = cms.PSet(
            nGeneralTracks = cms.PSet(
                type = cms.string("int"),
                src = cms.InputTag("collectionSizes", "nGeneralTracks"),
                doc = cms.string("Total number of generalTracks")
            ),
            nSiPixelClusters = cms.PSet(
                type = cms.string("int"),
                src = cms.InputTag("collectionSizes", "nSiPixelClusters"),
                doc = cms.string("Total number of siPixelClusters")
            ),
            nSiStripClusters = cms.PSet(
                type = cms.string("int"),
                src = cms.InputTag("collectionSizes", "nSiStripClusters"),
                doc = cms.string("Total number of siStripClusters")
            ),
            nHighPurityTracks = cms.PSet(
                type = cms.string("int"),
                src = cms.InputTag("collectionSizes", "nHighPurityTracks"),
                doc = cms.string("Total number of High Purity Tracks")
            ),
            nInitialStepTracks = cms.PSet(
                type = cms.string("int"),
                src = cms.InputTag("collectionSizes", "nInitialStepTracks"),
                doc = cms.string("Total number of Initial Step Tracks")
            ),
            nLateStepTracks = cms.PSet(
                type = cms.string("int"),
                src = cms.InputTag("collectionSizes", "nLateStepTracks"),
                doc = cms.string("Total number of Late Step Tracks")
            ),
        )
    )
    process.size_step = cms.Path(process.collectionSizes + process.collectionSizesTable)
    reco_idx = process.schedule.index(process.reconstruction_step)
    process.schedule.insert(reco_idx + 1, process.size_step)
    return process


def addPackedGenParticlesTable(process):
    from PhysicsTools.NanoAOD.common_cff import Var
    from PhysicsTools.NanoAOD.simpleCandidateFlatTableProducer_cfi import simpleCandidateFlatTableProducer

    process.packedGenParticlesTable = simpleCandidateFlatTableProducer.clone(
        src = cms.InputTag("packedGenParticles"),
        cut = cms.string(""),
        name = cms.string("GP"),
        doc = cms.string("All stable final-state gen particles (packedGenParticles, status=1)"),
        variables = cms.PSet(
            pt    = Var("pt",    float, precision=8),
            eta   = Var("eta",   float, precision=8),
            phi   = Var("phi",   float, precision=8),
            mass  = Var("mass",  float, precision=8),
            pdgId = Var("pdgId", int,   doc="PDG id"),
        )
    )
    process.genStatus1Step = cms.Path(process.packedGenParticlesTable)
    nano_idx = process.schedule.index(process.nanoAOD_step)
    process.schedule.insert(nano_idx, process.genStatus1Step)
    return process
