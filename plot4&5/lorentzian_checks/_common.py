"""Shared paths and helpers for the Lorentzian convergence checks."""
import importlib.util
import os
import pickle
import sys
import warnings

CHECK_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.dirname(CHECK_DIR)
REPO_DIR = os.path.dirname(PLOT_DIR)
sys.path.insert(0, REPO_DIR)  # use this repo's oqupy
warnings.simplefilter('ignore')

# Saved direct-TEMPO Lorentzian optimum (dt = 2/(w_c sqrt(3) 2), 2 controls/step)
SAVED_OPT = os.path.join(PLOT_DIR, 'opt',
                         'alpha0-03tmax11-0wc5-0sigma0-5lorentzian')
# Direct-TEMPO reference process tensor (epsrel 1e-7, dkmax 500), as written by
#   python ../generate_opt_filtered.py --sd lorentzian
REFERENCE_PT = os.path.join(PLOT_DIR, 'pt',
                            'alpha0-03wc5-0sigma0-5lorentzian.processTensor')


def load_rc():
    """Import ../generate_opt_lorentzian_rc.py as a module."""
    spec = importlib.util.spec_from_file_location(
        'rc', os.path.join(PLOT_DIR, 'generate_opt_lorentzian_rc.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def saved_optimum():
    with open(SAVED_OPT, 'rb') as f:
        return pickle.load(f)['optimization_result'].x
