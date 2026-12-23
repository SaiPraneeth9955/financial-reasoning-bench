"""Replay the immutable 48-example adapter on the new matched holdout."""
from bench import adapt
from bench.upgrade import OUT

adapt.MANIFEST = OUT / "manifest.json"
adapt.compare(variants=("pilot-lora",), output=OUT / "pilot-adapter.json")
