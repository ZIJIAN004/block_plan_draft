"""On PYTHONPATH of a benchmark run, so that vLLM's spawned engine process installs the pruned Markov head too."""
import importlib.machinery
import importlib.util
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.machinery.PathFinder.find_spec(  # the environment's own sitecustomize (GPU 0 memory guard) still runs
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or os.curdir) != _here])
if _spec and _spec.loader:
    _spec.loader.exec_module(importlib.util.module_from_spec(_spec))

if os.environ.get("MARKOV_GATE_MODE"):
    try:
        from bench.prune.hook import install
        install()
    except Exception as exc:  # site.py would only print it, and the run would go on as the stock arm
        print("MARKOV GATE FAILED: " + repr(exc), file=sys.stderr, flush=True)
        os._exit(3)
