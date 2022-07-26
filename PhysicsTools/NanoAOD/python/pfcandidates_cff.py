import FWCore.ParameterSet.Config as cms
from PhysicsTools.NanoAOD.common_cff import *

puppiCentral = cms.VPSet(
                 cms.PSet(
                  algoId           = cms.int32(5),  #0 is default Puppi
                  useCharged       = cms.bool(True),
                  applyLowPUCorr   = cms.bool(True),
                  combOpt          = cms.int32(0),
                  cone             = cms.double(0.4),
                  rmsPtMin         = cms.double(0.1),
                  rmsScaleFactor   = cms.double(1.0)
                 )
                )

puppiForward = cms.VPSet(
                cms.PSet(
                 algoId         = cms.int32(5),  #0 is default Puppi
                 useCharged     = cms.bool(False),
                 applyLowPUCorr = cms.bool(True),
                 combOpt        = cms.int32(0),
                 cone           = cms.double(0.4),
                 rmsPtMin       = cms.double(0.5),
                 rmsScaleFactor = cms.double(1.0)
                 )
                )

puppiChg = cms.EDProducer("PuppiProducer",
    candName = cms.InputTag('packedPFCandidates'),
    clonePackedCands = cms.bool(True),
    vertexName = cms.InputTag('offlineSlimmedPrimaryVertices'),
    applyCHS = cms.bool(False),
    useWeightChg = cms.bool(True),
    useExistingWeights = cms.bool(False),
    puppiDiagnostics = cms.bool(False),
    puppiForLeptons = cms.bool(False),
    UseFromPVLooseTight = cms.bool(False),
    UseDeltaZCut   = cms.bool(True),
    EtaMinUseDeltaZ = cms.double(2.4),
    DeltaZCut      = cms.double(0.3),
    NumOfPUVtxsForCharged = cms.uint32(2),
    DeltaZCutForChargedFromPUVtxs = cms.double(0.2),
    PtMaxCharged   = cms.double(20.),
    EtaMaxCharged   = cms.double(99999.),
    PtMaxNeutrals  = cms.double(200.),
    PtMaxNeutralsStartSlope = cms.double(20.),
    invertPuppi    = cms.bool  (False),
    useExp         = cms.bool  (False),
    MinPuppiWeight = cms.double(0.01),
    useWeightsNoLep    = cms.bool(False),
    vtxNdofCut     = cms.int32(4),
    vtxZCut        = cms.double(24),
    algos          = cms.VPSet(
     cms.PSet(
      etaMin = cms.vdouble(-0.01),
      etaMax = cms.vdouble(2.5),
      ptMin  = cms.vdouble(0.),
      MinNeutralPt   = cms.vdouble(0.2),
      MinNeutralPtSlope   = cms.vdouble(0.015),
      RMSEtaSF = cms.vdouble(1.0),
      MedEtaSF = cms.vdouble(1.0),
      EtaMaxExtrap = cms.double(2.0),
      puppiAlgos = puppiCentral
     ),
     cms.PSet(
      etaMin              = cms.vdouble( 2.5,  3.0),
      etaMax              = cms.vdouble( 3.0, 10.0),
      ptMin               = cms.vdouble( 0.0,  0.0),
      MinNeutralPt        = cms.vdouble( 1.7,  2.0),
      MinNeutralPtSlope   = cms.vdouble(0.08, 0.08),
      RMSEtaSF            = cms.vdouble(1.20, 0.95),
      MedEtaSF            = cms.vdouble(0.90, 0.75),
      EtaMaxExtrap        = cms.double( 2.0),
      puppiAlgos = puppiForward
     ),
    )
)

pfCandidatesTable = cms.EDProducer("SimpleCandidateFlatTableProducer",
    #src = cms.InputTag("packedPFCandidates"),
    src = cms.InputTag("puppiChg"),
    cut = cms.string(""), # filtered already above
    name = cms.string("PF"),
    doc  = cms.string("PF candidates"),
    singleton = cms.bool(False), # the number of entries is variable
    extension = cms.bool(False), # this is the main table for pf candidates
    variables = cms.PSet(CandVars,
        hasTrackDetails = Var("hasTrackDetails", bool, doc="if hasTrackDetails"),
        dz = Var("dz",float,doc="dz (with sign) wrt first PV, in cm",precision=10),
        dzError = Var("?hasTrackDetails()?dzError:-1", float, doc="dz Error wrt first PV, in cm", precision=10),
        d0 = Var("dxy",float,doc="dxy (with sign) wrt first PV, in cm",precision=10),
        d0Error = Var("?hasTrackDetails()?dxyError:-1", float, doc="dxy Error wrt first PV, in cm", precision=10),
        fromPV = Var("fromPV", int, doc="isolated track comes from PV"),
        puppiWeight = Var("puppiWeight", float, doc="PUPPI weight",precision=10),
        puppiWeightNoLep = Var("puppiWeightNoLep", float, doc="PUPPI weight (no lep)",precision=10),
        puppiWeightChg = Var("puppiWeightChg", float, doc="PUPPI weight (chg)",precision=10),
        alpha = Var("alpha", float, doc="Alpha for PUPPI weight", precision=10),
        alphaMed = Var("alphaMed", float, doc="Alpha med for PUPPI weight", precision=10),
        alphaRMS = Var("alphaRMS", float, doc="Alpha RMS for PUPPI weight", precision=10),
        status = Var("status", int, doc="Quality flag of PF cand"),
        trkChi2 = Var("?hasTrackDetails()?pseudoTrack().normalizedChi2():-1", float, doc="normalized trk chi2", precision=10),
        vertexChi2 = Var("vertexChi2", float, doc="vertexChi2 of PF cand"),
        vertexNdof = Var("vertexNdof", float, doc="vertexNdof of PF cand"),
        vertexNormalizedChi2 = Var("vertexNormalizedChi2", float, doc="vertexNormalizedChi2"),
        pvAssocQuality = Var("pvAssociationQuality()", int, doc="primary vertex association quality"),
        lostInnerHits = Var("lostInnerHits()", int, doc="lost inner hits"),
        trkQuality = Var("?hasTrackDetails()?pseudoTrack().qualityMask():0", int, doc="track quality mask"),
        # energy fractions
        rawCaloFraction = Var("rawCaloFraction", float, doc= "Raw Fraction of ECAL+HCAL energy over candidate energy"),
        hcalFraction = Var("hcalFraction", float, doc= "Fraction of Hcal for HF, neutral hadrons, and charged particles"),

        isIsolatedChargedHadron = Var("isIsolatedChargedHadron", bool, doc="Flag isolation (as in particle flow, i.e. at calorimeter surface rather than at PV) flag for charged hadrons"),

    ),
)
