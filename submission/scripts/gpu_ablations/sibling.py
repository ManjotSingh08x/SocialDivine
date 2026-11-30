"""Load a script of this folder by file name.

The scripts are named after the report section they back (e.g. 4-2_table_5_candidate_replay.py), which is not a
valid Python module name, so `import` cannot load them. load() runs the file once and caches it in sys.modules
under `name` (its old module name), so a script can use another one's functions.
"""
import importlib.util
import os
import sys


def load(fname, name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
