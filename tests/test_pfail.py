import jax
import jax.numpy as jnp
import numpy as np

from avlab import falsify as F
from avlab import pfail as P


def test_beta_mixture_density_integrates_to_one_and_fit_recovers_mean():
    a, b = jnp.array([2., 5, 1, 1, 3, 1, 1]), jnp.array([4., 2, 1, 1, 3, 1, 1])
    th = P.draw(jax.random.PRNGKey(0), 4000, a, b, 0.2)
    assert th.shape == (4000, 7) and float(th.min()) >= 0 and float(th.max()) <= 1
    # E[1/q] over q-draws equals the volume of the cube (= 1): importance weights are consistent
    assert abs(float(jnp.exp(-P.log_q(th, a, b, 0.2)).mean()) - 1.0) < 0.15
    a2, b2 = P.fit_beta(th, jnp.ones(4000))
    assert abs(float(a2[1] / (a2[1] + b2[1])) - 5 / 7) < 0.1


def test_estimate_runs_and_matches_budget_and_ablate_flag():
    e = P.estimate(jax.random.PRNGKey(1), S=1, n=32, n_f=64)
    assert e["n_sims"] == 96 and e["p"] >= 0 and e["lo"] <= e["hi"]
    m = P.monte_carlo(jax.random.PRNGKey(2), n=64)
    assert m["n_sims"] == 64
    th = jax.random.uniform(jax.random.PRNGKey(3), (64, 7))
    r0 = F.simulate(th)
    assert np.allclose(np.asarray(F.simulate(th, ablate=None)["min_gap"]), np.asarray(r0["min_gap"]))
