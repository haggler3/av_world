"""Data for Figure 1's map: Oakland's roads, one snapshot of every vehicle, and crash locations from a longer calibrated run.

    python paper/figures/map_data.py     # ~10 min on 4 CPU cores -> paper/figures/data/map.json
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from avlab import crashlog as CL  # noqa: E402
from examples import _common as C  # noqa: E402
from xnet import network as NW  # noqa: E402
from xnet import sim as X  # noqa: E402
from xnet.render import Tracks  # noqa: E402

net, geo, _ = NW.build("oakland")
roads = [{"pts": np.round(np.asarray(c[0]), 1).tolist(), "lanes": int(c[1]) + int(c[2]), "rank": int(c[3])} for c in geo.chains]
crashes, expo = CL.quick("oakland", copies=16, minutes=20.0, warm_minutes=3.0, seed=7, p_av=0.25)
# one snapshot of copy 0
J, nh = X.to_jnp(net), jnp.asarray(net["nh"])
sim = X.Sim(net, n_envs=1, seed=3, beh=C.calibrated(p_av=0.25))
sim.run(300.0)
st = jax.tree.map(lambda x: np.asarray(x)[0], sim.st)
a = st.alive
tr = Tracks(net, geo)
x, y, th = tr.pose(st.trk[a], st.s[a], st.length[a])
veh = {"x": np.round(x, 1).tolist(), "y": np.round(y, 1).tolist(), "th": np.round(th, 2).tolist(), "av": st.av[a].astype(int).tolist(),
       "kind": st.kind[a].astype(int).tolist(), "v": np.round(st.v[a], 1).tolist(), "len": np.round(st.length[a], 1).tolist()}
out = {"bbox": [float(b) for b in geo.bbox], "roads": roads, "vehicles": veh, "nodes": np.round(geo.node_xy, 1).tolist(),
       "signal": np.asarray(net["node_signal"]).astype(int).tolist(),
       "crashes": {k: crashes[k].tolist() for k in ("x", "y", "kind", "impact_kmh", "av_involved")},
       "veh_hours": float(expo["vehicle_hours"].sum()), "copies": 16, "minutes": 20.0}
os.makedirs("paper/figures/data", exist_ok=True)
json.dump(out, open("paper/figures/data/map.json", "w"))
print(len(roads), "roads", len(veh["x"]), "vehicles", len(crashes), "crashes in", out["veh_hours"], "vehicle-hours")
