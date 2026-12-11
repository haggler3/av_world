"""A track hold for the reflex sensor: bridge bursts of reflex misses by predicting the last reflex reading forward.

`avlab.reflexfault` showed that 15 % reflex misses cost little when independent and 3.6 times the crashes of a perfect
reflex when they come in 1 s bursts: during a burst the AV falls back to the 2.0 s delayed view. This module keeps the last
reflex reading alive through a burst, as a single-target tracker does when detections drop out ("coasting").
`xnet/`, `avlab.reflex` and `avlab.reflexfault` are untouched.

Per AV row and per 0.2 s step, with the same random draws as `avlab.reflexfault` (so hold_s = 0 reproduces it exactly):

    obs_lr, mem_lr = latency.perceive(obs_true, mem_lr)            # 2.0 s delayed view, constant-velocity prediction
    miss_t, g_r    = as avlab.reflexfault (Markov misses, relative range noise)
    det     = true leader and g <= range_m and not miss_t           # a fresh reflex reading
    track   : on det store (g_r, v_lead), age 0
              else if age < hold_s / DT: g_h <- g_h - (v - v_h) DT, age += 1  (coast at constant velocity)
              drop the track when it is older than hold_s or g_h > range_m
    reading = fresh reading where det, coasted track where held
    use     = reading exists and (obs_lr shows no leader or reading gap < shown gap)
    shown   = reading where use, else obs_lr's leader

    from avlab import reflexhold as RH
    out = RH.run(RH.Hold(p_miss=0.15, burst_s=1.0, hold_s=1.0), E=32, seconds=600)
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from avlab import latency as LT
from avlab import reflexfault as RX
from avlab import tracker as TR

DT = TR.DT
NONE = 10 ** 6


class Hold(NamedTuple):
    delay_s: float = 2.0      # delay of the long-range view [s]
    compensate: bool = True
    accel: bool = False
    range_m: float = 10.0     # reach of the reflex sensor [m]
    p_miss: float = 0.0       # stationary share of steps the reflex misses a leader in range
    burst_s: float = DT       # mean length of a run of reflex misses [s]
    sigma: float = 0.0        # relative standard deviation of the reflex range reading
    hold_s: float = 0.0       # coast a lost reflex track for this long [s]; 0 = avlab.reflexfault


class Mem(NamedTuple):
    lr: tuple            # avlab.latency memory
    miss: jnp.ndarray    # [N] bool, Markov state of the reflex
    g: jnp.ndarray       # [N] tracked reflex gap [m]
    vl: jnp.ndarray      # [N] tracked leader speed [m/s]
    age: jnp.ndarray     # [N] steps since the last reflex reading (NONE = no track)


def fault_of(m: Hold):
    return RX.Fault(m.delay_s, m.compensate, m.accel, m.range_m, m.p_miss, m.burst_s, m.sigma)


def init_mem_for(m: Hold):
    lr0 = LT.init_mem_for(RX.latency_of(fault_of(m)))
    return lambda n: Mem(lr0(n), jnp.zeros(n, bool), jnp.full(n, 150.0), jnp.zeros(n), jnp.full(n, NONE, jnp.int32))


def perceive(obs, key, mem: Mem, m: Hold):
    f = fault_of(m)
    obs_lr, lr2 = LT.perceive(obs, key, mem.lr, RX.latency_of(f))
    n = obs.shape[0]
    L = max(m.burst_s / DT, 1.0)
    q = TR.onset_prob(TR.Perception(m.p_miss, m.burst_s))
    k = jax.random.fold_in(key, RX.SALT)
    u = jax.random.uniform(k, (n,))
    miss = jnp.where(mem.miss, u < 1.0 - 1.0 / L, u < q)
    if m.range_m <= 0:
        return obs_lr, mem._replace(lr=lr2, miss=miss)
    v = 15.0 * obs[:, 0]
    has, g, vl = obs[:, 8] > 0.5, 50.0 * obs[:, 9], 15.0 * obs[:, 10]
    g_r = g
    if m.sigma > 0:
        g_r = jnp.maximum(g * (1.0 + m.sigma * jax.random.normal(jax.random.fold_in(k, 1), (n,))), 0.0)
    det = has & (g <= m.range_m) & ~miss
    hold_n = int(round(m.hold_s / DT))
    g_c = jnp.maximum(mem.g - (v - mem.vl) * DT, 0.0)
    held = ~det & (mem.age < hold_n) & (g_c <= m.range_m)
    g_t = jnp.where(det, g_r, jnp.where(held, g_c, 150.0))
    vl_t = jnp.where(det, vl, jnp.where(held, mem.vl, 0.0))
    age = jnp.where(det, 0, jnp.where(held, mem.age + 1, NONE))
    has_lr, g_lr, vl_lr = obs_lr[:, 8] > 0.5, 50.0 * obs_lr[:, 9], 15.0 * obs_lr[:, 10]
    use = (det | held) & (~has_lr | (g_t < g_lr))
    cols = TR.leader_cols(v, has_lr | use, jnp.where(use, g_t, g_lr), jnp.where(use, vl_t, vl_lr), obs.dtype)
    out = obs_lr
    for j, col in cols.items():
        out = out.at[:, j].set(jnp.where(use, col, obs_lr[:, j]))
    return out, Mem(lr2, miss, g_t, vl_t, age)


def run(m: Hold, **kw):
    """E copies with half AVs driven by the IDM baseline behind the fused view; see `avlab.tracker.run` for arguments."""
    return TR.run(m, perceive_fn=perceive, init_fn=init_mem_for(m), **kw)
