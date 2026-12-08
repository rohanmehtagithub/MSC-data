import gzip
import os

import numpy as np
import pytest
import stim

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def load_circuit(name):
    with gzip.open(os.path.join(DATA, name), 'rt') as fh:
        return stim.Circuit(fh.read())


@pytest.fixture(scope='session')
def fd3u_circuit():
    return load_circuit('fd3u.stim.gz')


@pytest.fixture(scope='session')
def fd3u_fixture(fd3u_circuit):
    """10,000 kept shots of the fd3 unitary-growth circuit (stim seed
    424242) with the production t* and R (interpreted and compiled
    production arms agreed bitwise when the fixture was made)."""
    fx = np.load(os.path.join(DATA, 'fd3u_10k.npz'))
    nd = fd3u_circuit.num_detectors
    # the fixture packs W_gap = num_detectors + 1 columns (the last is the
    # observable column of the production sampler, always 0 here)
    full = np.unpackbits(fx['packed'], axis=1, count=nd + 1,
                         bitorder='little').astype(bool)
    assert not full[:, nd].any()
    return dict(rows=full[:, :nd], tstar=fx['tstar'], R=fx['R'],
                graph_sha=str(fx['graph_sha']), seed=int(fx['seed']))


@pytest.fixture(scope='session')
def fd3u_cal(fd3u_circuit):
    import caliper
    return caliper.Caliper(fd3u_circuit)


@pytest.fixture(scope='session')
def gd3_reference():
    ref = np.load(os.path.join(DATA, 'gd3_reference.npz'))
    nd = int(ref['num_detectors'])
    rows = np.unpackbits(ref['packed'], axis=1, count=nd,
                         bitorder='little').astype(bool)
    return dict(rows=rows, tstar=ref['tstar'], R=ref['R'],
                postselected=ref['postselected'], hidden=ref['hidden'],
                graph_sha=str(ref['graph_sha']), seed=int(ref['seed']),
                circuit=load_circuit('gd3_end2end.stim.gz'))


def report(name, n, bitwise, max_dr=None, extra=''):
    """One line per comparison, printed with pytest -s / -rA."""
    s = f'[{name}] shots={n} bitwise={bitwise}'
    if max_dr is not None:
        s += f' max|dR|={max_dr:.3e}'
    print(s + (' ' + extra if extra else ''))
