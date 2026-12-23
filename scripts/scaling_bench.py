"""Throughput of the city simulator as the batch of area copies grows, on whatever devices JAX sees.

    python scripts/scaling_bench.py --out results/scaling/cpu4.json                     # 1 CPU device (XLA's intra-op threads)
    python scripts/scaling_bench.py --cpu-devices 4 --shard --out results/scaling/cpu4_shard.json
    python scripts/scaling_bench.py --copies 1,8,64,256,1024 --out results/scaling/gpu.json   # on a GPU host

For every batch size E it warms E copies of the area, compiles a lax.scan rollout of `--steps` 0.2 s steps, then times
`--reps` further rollouts (compilation excluded). It reports area-steps/s (one area copy advanced by one step),
simulated seconds per wall-clock second, and vehicle-steps/s (live vehicles x steps). `--policy` drives the AVs with the
bundled PPO policy instead of the rule-based AV. `--shard` lays the copies over all devices with a NamedSharding (the
same code path that spreads copies over several GPUs).
"""
import argparse
import json
import os
import platform
import sys
import time

if "--cpu-devices" in sys.argv:  # must be set before jax is imported
    n = sys.argv[sys.argv.index("--cpu-devices") + 1]
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={n}"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import av_world  # noqa: E402
from xnet import sim as X  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="oakland")
    ap.add_argument("--copies", default="1,2,4,8,16,32,64")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warm", type=float, default=300.0)
    ap.add_argument("--p-av", type=float, default=0.25)
    ap.add_argument("--policy", action="store_true")
    ap.add_argument("--shard", action="store_true")
    ap.add_argument("--cpu-devices", type=int, default=0)
    ap.add_argument("--out", default="results/scaling/bench.json")
    a = ap.parse_args()
    devs = jax.devices()
    info = {"platform": devs[0].platform, "device_kind": devs[0].device_kind, "n_devices": len(devs), "jax": jax.__version__,
            "cpu_count": os.cpu_count(), "machine": platform.machine(), "area": a.area, "steps": a.steps, "p_av": a.p_av,
            "policy": "ppo" if a.policy else "rule", "shard": a.shard}
    print(json.dumps(info), flush=True)
    pol = av_world.load_policy() if a.policy else None
    rows = []
    for E in [int(c) for c in a.copies.split(",")]:
        if a.shard and E % len(devs):
            continue
        env = av_world.make(a.area, n_envs=E, beh=dict(p_av=a.p_av))
        st = env.reset(seed=0, warm_s=0.0)
        if a.shard:
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as PS
            mesh = Mesh(np.array(devs), ("copies",))
            st = jax.device_put(st, NamedSharding(mesh, PS("copies")))
        # warm-up: `--warm` simulated s so the area holds its steady-state traffic (~5 min), then compile the timed rollout
        for w in range(int(a.warm / (300 * X.DT))):
            st, _ = env.rollout(st, None, 300, key=jax.random.PRNGKey(100 + w))
        t0 = time.time()
        st, _ = env.rollout(st, pol, a.steps, key=jax.random.PRNGKey(2))
        jax.block_until_ready(st.t)
        compile_s = time.time() - t0
        times, veh = [], []
        for r in range(a.reps):
            veh.append(float(jnp.mean(jnp.sum(st.alive, axis=-1))))
            t0 = time.time()
            st, tr = env.rollout(st, pol, a.steps, key=jax.random.PRNGKey(3 + r))
            jax.block_until_ready(st.t)
            times.append(time.time() - t0)
        dt = float(np.median(times))
        nv = float(np.mean(veh))
        row = {"copies": E, "s_per_rollout": round(dt, 4), "compile_plus_first_s": round(compile_s, 2),
               "area_steps_per_s": E * a.steps / dt, "sim_s_per_s": E * a.steps * X.DT / dt,
               "vehicles_per_copy": nv, "vehicle_steps_per_s": E * a.steps * nv / dt,
               "ms_per_step": 1000 * dt / a.steps}
        rows.append(row)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        del env, st
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"info": info, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
