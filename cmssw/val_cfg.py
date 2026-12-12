import os
import FWCore.ParameterSet.Config as cms
process = cms.Process("VAL")
process.load("FWCore.MessageService.MessageLogger_cfi")
process.MessageLogger.cerr.FwkReport.reportEvery = 20000
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(int(os.environ.get("NEV", "-1"))))
process.source = cms.Source("PoolSource", fileNames=cms.untracked.vstring(os.environ["INFILE"]))
process.TFileService = cms.Service("TFileService", fileName=cms.string(os.environ["OUTFILE"]))
process.val = cms.EDAnalyzer("PhoVal")
process.p = cms.Path(process.val)
