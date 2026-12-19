"""Who meets whom at junctions (2026-12-19): the other party of junction crashes, and the random-mixing test."""
from itertools import product
from math import comb

import jax
import jax.numpy as jnp
import numpy as np

from avlab import crashlog as CL
from avlab import whojunc as WJ
from xnet import network as NW
from xnet import sim as X


def test_junction_partners_are_reciprocal_and_typed():
    net, geo, _ = NW.build("oakland")
    J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
    from avrl import ladder as LD
    behs = [X.Behaviour(**(dict(LD.knobs()) | dict(sight=30.0, sight_gap=1.0, p_av=0.5)))] * 8
    B = jax.tree.map(lambda *x: jnp.asarray(x, jnp.float32), *behs)
    st = jax.vmap(X.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(99), 8), J, 1024)
    _, buf = CL.Logger(J, nh, B, cap=256, chunk_s=60.0).run(st, 360.0)
    rows = CL.table(buf)
    j = rows["role"] == 2
    assert j.sum() > 0
    assert (rows["other"][j] >= 0).all() and (rows["other"][j] != rows["slot"][j]).all()
    keys = set(zip(rows["copy"][j], rows["slot"][j], np.round(rows["t"][j] * 10).astype(int)))
    back = [(c, o, t) in keys for c, o, t in zip(rows["copy"][j], rows["other"][j], np.round(rows["t"][j] * 10).astype(int))]
    assert all(back)  # a junction crash wrecks both cars, so each names the other
    p = WJ.junction_pairs(rows)
    assert 2 * len(p["a"]) == j.sum() and sum(WJ.pair_types(p)) == len(p["a"])


def _brute(n, nA):
    """P(n_HA = h) by enumerating all orderings of nA AV ends and 2n - nA human ends into n pairs."""
    pr = {}
    tot = comb(2 * n, nA)
    for bits in product((0, 1), repeat=2 * n):
        if sum(bits) != nA:
            continue
        h = sum(bits[2 * i] != bits[2 * i + 1] for i in range(n))
        pr[h] = pr.get(h, 0) + 1 / tot
    return pr


def test_mixing_test_matches_enumeration():
    n, nA = 5, 4
    pr = _brute(n, nA)
    for h, p in pr.items():
        assert abs(np.exp(WJ._logp(n, h, nA)) - p) < 1e-12
    r = WJ.mixing_test(n_hh=1, n_ha=4, n_aa=0)  # nA = 4
    assert abs(r["p_low"] - pr[4]) < 1e-12
    assert abs(r["p"] - sum(p for p in pr.values() if p <= pr[4] + 1e-15)) < 1e-12
    assert abs(r["exp_aa"] - sum(p * (nA - h) / 2 for h, p in pr.items())) < 1e-12 and r["M"] == 0.0
    big = WJ.mixing_test(60, 40, 0)  # far fewer AA pairs than chance
    assert big["p"] < 0.05 and big["exp_aa"] > 3 and big["M"] == 0.0
