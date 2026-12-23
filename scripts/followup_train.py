"""Fit and evaluate a new adapter without modifying the pilot."""
from bench import adapt
from bench.data import ROOT
from bench.upgrade import OUT

adapt.MANIFEST = OUT / "manifest.json"
adapt.LOG = OUT / "training.json"
adapt.ADAPTER = ROOT / "models" / "followup_adapter"
adapt.train(300, 1200, False)
adapt.compare()
