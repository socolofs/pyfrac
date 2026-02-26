"""
test_model_objects.py
---------------------

Unit tests for the model objects in the `siahaan_model` module of `siahaan_py`.

"""
# S. Socolofsky, February 2025, Texas A&M University, <socolofs@tamu.edu>

import pyfrac
from pyfrac import siahaan_model

import types

def test_exists():
    """
    Check that the `siahaan_model` module can be imported
    
    """
    assert isinstance(siahaan_model, types.ModuleType) == True

