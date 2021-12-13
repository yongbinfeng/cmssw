from CRABClient.UserUtilities import config
config = config()
config.General.workArea = "crab_projects"
config.General.transferOutputs = True
config.General.transferLogs = False
config.General.requestName = "production_PFCand_NanoAOD_1213_QCD_Pt-15to7000_TuneCP5_Flat2018_13TeV_pythia8"

config.JobType.pluginName = "Analysis"
config.JobType.psetName = "test_cfg.py"
config.JobType.allowUndistributedCMSSW = True
config.JobType.maxMemoryMB = 4000
config.JobType.numCores = 4

config.Data.outLFNDirBase = "/store/user/yofeng/PFCands/"
config.Data.publication = False
config.Data.outputDatasetTag= "NanoAOD_1213"
config.Data.inputDataset = "/QCD_Pt-15to7000_TuneCP5_Flat2018_13TeV_pythia8/RunIISummer20UL16MiniAODv2-106X_mcRun2_asymptotic_v17-v1/MINIAODSIM"
config.Data.splitting = "FileBased"
config.Data.unitsPerJob = 1
config.Data.totalUnits = 30

config.Site.storageSite = "T3_US_FNALLPC"
