"""Every module of the command line starts and prints its help."""

import pytest

from conftest import run_pyramid

MODULES = ['NESTOR', 'PILOT', 'NESTOR_SURV', 'PILOT_SURV', 'ENSEMBLE', 'SLIC', 'DaTrax', 'FS', 'HyPerTune', 'PREDICT', 'VIEWER']


def test_main_help():

	assert 'NESTOR' in run_pyramid('--help').stdout


@pytest.mark.parametrize('module', MODULES)
def test_module_help(module):

	assert 'usage' in run_pyramid(module, '--help').stdout.lower()
