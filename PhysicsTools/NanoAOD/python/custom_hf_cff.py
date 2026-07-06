import FWCore.ParameterSet.Config as cms
from PhysicsTools.NanoAOD.common_cff import *
from PhysicsTools.NanoAOD.simpleGenParticleFlatTableProducer_cfi import simpleGenParticleFlatTableProducer

caloTowerTable = cms.EDProducer("SimpleCaloTowerFlatTableProducer",
    src = cms.InputTag("towerMaker"),
    name = cms.string("CaloTower"),
    doc = cms.string("CaloTowers: projective sums of ECAL+HCAL RecHits per (ieta,iphi) cell"),
    cut = cms.string(""),
    singleton = cms.bool(False),
    extension = cms.bool(False),
    variables = cms.PSet(
        pt          = Var("pt",            float, doc="transverse momentum", precision=10),
        eta         = Var("eta",           float, doc="pseudorapidity", precision=10),
        phi         = Var("phi",           float, doc="azimuthal angle", precision=10),
        emEnergy    = Var("emEnergy()",    float, doc="ECAL energy (or E_long - E_short for HF)", precision=10),
        hadEnergy   = Var("hadEnergy()",   float, doc="HCAL energy (or 2*E_short for HF)", precision=10),
        outerEnergy = Var("outerEnergy()", float, doc="HO energy", precision=10),
        emEt        = Var("emEt()",        float, doc="ECAL transverse energy", precision=10),
        hadEt       = Var("hadEt()",       float, doc="HCAL transverse energy", precision=10),
        ieta        = Var("ieta()",        int,   doc="tower ieta"),
        iphi        = Var("iphi()",        int,   doc="tower iphi"),
        ecalTime    = Var("ecalTime()",    float, doc="energy-weighted ECAL time (ns)", precision=10),
        hcalTime    = Var("hcalTime()",    float, doc="energy-weighted HCAL time (ns)", precision=10),
        numCrystals = Var("numCrystals()", int,   doc="number of ECAL crystals in tower"),
    ),
)

pfCandidateTable = cms.EDProducer("SimplePFCandidateFlatTableProducer",
    src = cms.InputTag("particleFlow"),
    name = cms.string("RecoPFCand"),
    doc = cms.string("Reconstructed reco::PFCandidates from particleFlow"),
    cut = cms.string(""),
    singleton = cms.bool(False),
    extension = cms.bool(False),
    variables = cms.PSet(
        pt            = Var("pt",              float, doc="transverse momentum", precision=10),
        eta           = Var("eta",             float, doc="pseudorapidity", precision=10),
        phi           = Var("phi",             float, doc="azimuthal angle", precision=10),
        mass          = Var("mass",            float, doc="mass", precision=10),
        energy        = Var("energy()",        float, doc="total energy", precision=10),
        charge        = Var("charge()",        int,   doc="charge"),
        pdgId         = Var("pdgId()",         int,   doc="PDG id (211=ch.hadron, 130=n.hadron, 22=photon, 11=e, 13=mu, 1=HF had, 2=HF EM)"),
        ecalEnergy    = Var("ecalEnergy()",    float, doc="ECAL energy (corrected)", precision=10),
        hcalEnergy    = Var("hcalEnergy()",    float, doc="HCAL energy (corrected)", precision=10),
        rawEcalEnergy = Var("rawEcalEnergy()", float, doc="ECAL energy (raw)", precision=10),
        rawHcalEnergy = Var("rawHcalEnergy()", float, doc="HCAL energy (raw)", precision=10),
    ),
)

allGenParticleTable = simpleGenParticleFlatTableProducer.clone(
    src = cms.InputTag("genParticles"),
    name = cms.string("AllGenPart"),
    doc = cms.string("Generator-level final-state particles (status == 1)"),
    cut = cms.string("status == 1"),
    variables = cms.PSet(
        pt     = Var("pt",       float, doc="transverse momentum", precision=10),
        eta    = Var("eta",      float, doc="pseudorapidity", precision=10),
        phi    = Var("phi",      float, doc="azimuthal angle", precision=10),
        mass   = Var("mass",     float, doc="mass", precision=10),
        pdgId  = Var("pdgId()",  int,   doc="PDG id"),
        status = Var("status()", int,   doc="particle status (1=stable)"),
        charge = Var("charge()", int,   doc="charge"),
    ),
)

hfSumTable = cms.EDProducer("HFSumTableProducer",
    towerSrc    = cms.InputTag("towerMaker"),
    pfSrc       = cms.InputTag("particleFlow"),
    genSrc      = cms.InputTag("genParticles"),
    hfRecHitSrc = cms.InputTag("hfreco"),
    etaCut      = cms.double(3.0),
)

hfRecHitTable = cms.EDProducer("HFRecHitTableProducer",
    hfRecHitSrc = cms.InputTag("hfreco"),
    hfDigiSrc   = cms.InputTag("hcalDigis"),
)


def addHFCustomTables(process, saveCollections=False, saveGen=True):
    """Add HF summary table (always) and optionally the full per-object collections.

    Args:
        saveCollections: if True, also write CaloTower and RecoPFCand tables.
        saveGen: if True and saveCollections is True, also write AllGenPart table.
                 Set False when running on data (no genParticles in event).
    """
    process.hfSumTable    = hfSumTable
    process.hfRecHitTable = hfRecHitTable
    task = cms.Task(process.hfSumTable, process.hfRecHitTable)

    if saveCollections:
        process.caloTowerTable   = caloTowerTable
        process.pfCandidateTable = pfCandidateTable
        task.add(process.caloTowerTable, process.pfCandidateTable)
        if saveGen:
            process.allGenParticleTable = allGenParticleTable
            task.add(process.allGenParticleTable)

    process.hfCustomTablesTask = task
    process.nanoTableTaskCommon.add(process.hfCustomTablesTask)
    return process
