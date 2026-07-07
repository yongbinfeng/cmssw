from CRABClient.UserUtilities import config

config = config()

# ── General ───────────────────────────────────────────────────────────────────
config.General.requestName    = 'HFStudies_JetMET1_Run2026D'
config.General.workArea       = 'crab_projects'
config.General.transferOutputs = True
config.General.transferLogs   = True

# ── Job type ──────────────────────────────────────────────────────────────────
config.JobType.pluginName  = 'Analysis'
config.JobType.psetName    = 'PhysicsTools/NanoAOD/test/step1_RAW2DIGI_L1Reco_RECO_PAT_NANO.py'
config.JobType.pyCfgParams = ['maxEvents=-1']   # CRAB controls splitting
config.JobType.maxMemoryMB = 8000   # ~1 GB/thread for 8 threads
config.JobType.numCores    = 8      # matches process.options.numberOfThreads=8

# ── Input data ────────────────────────────────────────────────────────────────
config.Data.inputDataset     = '/JetMET1/Run2026D-v1/RAW'
config.Data.inputDBS         = 'global'
config.Data.splitting        = 'EventAwareLumiBased'
config.Data.unitsPerJob      = 50000   # events per job → ~100 jobs for 5M events
config.Data.totalUnits       = 5000000
config.Data.publication      = False
config.Data.outputDatasetTag = 'HFStudies_NanoAOD_Run2026D'

# ── Output ────────────────────────────────────────────────────────────────────
# /eos/cms/store/... maps to LFN /store/...
config.Data.outLFNDirBase = '/store/group/phys_pf/yofeng/HFStudies/'

config.Site.storageSite = 'T2_CH_CERN'
