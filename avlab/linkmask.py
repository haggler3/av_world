"""Link masks chosen by a rule: by speed limit, by a share of a pool's length, or matched in length to another mask.

`xnet.sim.patch_links` draws a random set of links over the whole city. Questions such as "is fog worse on fast streets?"
need masks drawn from a chosen pool. Every mask is a boolean array over links and can go into the jnp network as
J["link_fog"] (fog banks, `Behaviour.sight`) or J["link_patch"] (patchy friction, `Behaviour.patch_friction`).

    pool(net, lo_kmh, hi_kmh)            links with lo < limit <= hi (km/h)
    sample(net, pool, length_m, seed)    random links from the pool, added in random order while the total length stays
                                         <= length_m (the first link is always taken)
    matched(net, ref, pool, seed, k=1)   sample(pool \\ ref) with k times the length of ref
    describe(net, mask)                  number of links, length, share of city length, limits present
    set_limit(net, mask, kmh)            a copy of net (numpy or jnp dict) with link_v = kmh / 3.6 on the masked links:
                                         a per-street speed limit change (the limit caps desired speed on the link and
                                         sets entry speed; routes are not recomputed)

    python -m avlab.linkmask             # the Oakland speed classes
"""
import numpy as np


def _len(net):
    return np.asarray(net["link_len"], float)


def pool(net, lo_kmh=0.0, hi_kmh=1e9):
    v = np.asarray(net["link_v"], float) * 3.6
    return (v > lo_kmh + 1e-6) & (v <= hi_kmh + 1e-6)


def sample(net, pool_mask, length_m, seed=0):
    pool_mask = np.asarray(pool_mask, bool)
    idx = np.nonzero(pool_mask)[0]
    if len(idx) == 0:
        raise ValueError("empty pool")
    order = np.random.default_rng(seed).permutation(idx)
    cum = np.cumsum(_len(net)[order])
    take = cum <= length_m + 1e-9
    take[0] = True
    mask = np.zeros(len(pool_mask), bool)
    mask[order[take]] = True
    return mask


def matched(net, ref, pool_mask, seed=0, k=1.0):
    ref = np.asarray(ref, bool)
    return sample(net, np.asarray(pool_mask, bool) & ~ref, k * _len(net)[ref].sum(), seed)


def describe(net, mask):
    mask, L = np.asarray(mask, bool), _len(net)
    v = np.asarray(net["link_v"], float)[mask] * 3.6
    return {"links": int(mask.sum()), "length_m": float(L[mask].sum().round(1)),
            "share_of_city": float((L[mask].sum() / L.sum()).round(4)), "limits_kmh": sorted({float(x) for x in v.round()})}


def set_limit(net, mask, kmh):
    """Copy of net with the speed limit on the masked links set to kmh. Works on the numpy network and on X.to_jnp(net)."""
    mask = np.asarray(mask, bool)
    v = net["link_v"]
    if mask.shape != tuple(v.shape):
        raise ValueError(f"mask has {mask.shape[0]} links, network has {v.shape[0]}")
    if isinstance(v, np.ndarray):
        new = np.where(mask, kmh / 3.6, v).astype(v.dtype)
    else:
        import jax.numpy as jnp
        new = jnp.where(jnp.asarray(mask), jnp.asarray(kmh / 3.6, v.dtype), v)
    return dict(net) | {"link_v": new}


if __name__ == "__main__":
    from xnet import network as NW
    net, _, _ = NW.build("oakland")
    for name, (lo, hi) in {"<= 45 km/h": (0, 45), "> 45 km/h": (45, 1e9)}.items():
        print(name, describe(net, pool(net, lo, hi)))
