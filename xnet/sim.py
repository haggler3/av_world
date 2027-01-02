"""A batched, pure-JAX microsimulation of a whole road network (xnet.network): car following on every lane, lane changes
and zipper merges, junctions with signals / two-way stops / all-way stops, gap acceptance and right-of-way at every
conflict point inside a junction, pedestrians on crosswalks, buses at stops, double-parked deliveries, breakdowns, crash
wrecks that block a lane, congestion-aware routing, and the risky human behaviour of xworld.

Vehicles live on "tracks": a lane of a link (2 * link + lane) or a path through a junction box (2 * L + move). Each step
(DT = 0.2 s), for every vehicle slot at once:

  sort all vehicles by (track, position)  -> leader on the same track, gaps on the other lane, the last car on the next track
  signals and stop signs, right of way (priority by approach and turn; first to stop goes first among equals),
  gap acceptance against cars in the box and cars arriving, room after the box ("don't block the box"), crosswalks
  -> IDM car following toward the leader / stop line / a stopped bus, delivery van, breakdown or wreck
  -> lane changes: mandatory (turn lane, lane ends: zipper merge) and discretionary (pass a slow or stopped car);
     passing a blocked single lane on the opposing lane when it is clear
  -> crashes: rear-end, angle, left-turn, sideswipe, merge (a rear-end within 3 s of a lane change, or two moves
     joining one lane inside a box), pedestrian, bicycle; crashed vehicles stay as wrecks for a few minutes
  -> AVs: a learned policy or the rule-based driver, under no filter, the IDM envelope or a control barrier function
  -> moves between tracks, trips that finish, gridlock teleports, new trips from the map edge and parking

Everything has a fixed shape, so `jax.vmap` runs many copies (seeds, behaviour mixes) of the area at once.
"""
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

DT = 0.2
OBS_DIM = 28  # AV policy observation (see step)
SCALE = 32768  # sort key = track * SCALE + position in 1/8 m
CRASH_NAMES = ("rear-end", "angle", "left-turn", "sideswipe", "merge", "pedestrian", "bicycle")
AV_CRASH = tuple("av_" + c for c in CRASH_NAMES)  # crashes of each type with an AV involved
# long-tail signatures: a crash (or fault) with a named cause, counted per event
TAILS = ("tail_stalled", "tail_pileup", "tail_distracted", "tail_masked_ped", "tail_phantom", "tail_blind", "tail_cutin",
         "tail_squeeze", "blackouts", "ghosts",
         # impact severity: how many vehicles struck a pedestrian / rear-ended another, and the sum of their speeds (strike) or closing speeds (m/s)
         "imp_ped_n", "imp_ped_speed", "imp_rear_n", "imp_rear_closing", "imp_stalled_closing")
METRICS = ("entered", "finished", "trip_s", "spawned", "blocked", "teleports") + CRASH_NAMES + (
    "red_runs", "lane_changes", "veh_s", "veh_m", "breakdowns", "stops", "passes", "peds", "rlr_crashes",
    "av_finished", "av_trip_s", "av_veh_s", "av_veh_m", "av_hard", "av_jerk2", "av_crash", "av_red", "av_near", "av_shield") + \
    AV_CRASH + ("av_veto_junction", "av_veto_merge", "av_h_neg", "bikes", "bike_s") + TAILS
NM = len(METRICS)
CAR, BUS, VAN, BIKE = 0, 1, 2, 3


class Behaviour(NamedTuple):
    """Per-driver probabilities (per-second hazards for distraction and breakdowns); defaults = xworld's calibration."""
    p_red: float = 0.0514
    red_window: float = 0.3
    p_nolook: float = 1.13e-5
    p_nosignal: float = 0.0
    p_aggressive: float = 0.2
    distract_rate: float = 1.93e-7
    p_av: float = 0.0
    p_bus: float = 0.03
    p_van: float = 0.05
    p_park: float = 0.3  # a delivery van double-parks on a link of tertiary class or above
    breakdown_rate: float = 2e-6  # per second of driving
    p_ped_violate: float = 0.03  # a pedestrian crosses against the signal / without a gap
    demand: float = 1.0  # multiplier on the network's inferred demand
    ped_scale: float = 1.0  # multiplier on the pedestrian rates
    p_bike: float = 0.03  # share of new trips that are cyclists (~20 km/h, in the lane)
    friction: float = 1.0  # road friction: the hardest possible braking is 9 m/s^2 x friction (wet ~0.6, snow ~0.3)
    # patchy friction (1 = off): on links marked by the optional net["link_patch"] mask (xnet.sim.patch_links) the road
    # friction is friction x patch_friction; with no mask in the network this field is never read
    patch_friction: float = 1.0
    perception_noise: float = 0.0  # AVs see gaps x (1 + noise x N(0, 1)), clipped to +-3 sigma
    p_close_pass: float = 5e-4  # an aggressive or distracted human overtaking a cyclist clips them
    # the continuous tail of everyday human driving (0 = off): lognormal headways, acceleration noise, brake pulses; fitted to real logs by avlab.calibrate_drivers
    T_med: float = 0.0  # median time headway [s] of human drivers (> 0: T = T_med * exp(T_sigma * N(0, 1)) instead of 1.0-1.8 s)
    T_sigma: float = 0.0
    accel_noise: float = 0.0  # standard deviation [m/s^2] of white noise added to every human driver's acceleration each step
    pulse_rate: float = 0.0  # per second, a human driver brakes at pulse_a for one second without a visible reason
    pulse_a: float = 4.5
    p_tailgate: float = 0.0  # share of human drivers who keep a time headway of 0.35-0.7 s instead of 1.0-1.8 s (0 = off)
    p_dart: float = 0.0  # a pedestrian steps out from behind a stopped bus or van at a crosswalk without checking for traffic (0 = off)
    # AV perception faults (0 = off): a blackout hides the leader and the stop target for 0.6-2 s; a ghost is a phantom
    # obstacle 12 m ahead for 0.6-2 s (phantom braking). Per-second hazards per AV.
    p_blind: float = 0.0
    p_ghost: float = 0.0
    # adversarial humans (1 = off), see xnet.adversary: multipliers on the hazard of a human mistake when it is aimed at an
    # AV: distraction of the driver right behind an AV (adv_dist), a breakdown right in front of an AV (adv_brk), and
    # squeezing into a gap in front of an AV (adv_cut: the gap a human accepts is divided by it). adv_budget 1 keeps the
    # expected number of mistakes unchanged (the hazard of everyone else is lowered); 0 only adds.
    adv_dist: float = 1.0
    adv_brk: float = 1.0
    adv_cut: float = 1.0
    adv_budget: float = 1.0
    # limited sight for human drivers (fog, night, heavy rain; 0 = off) [m]: a leader, stop line, crosswalk or parked van
    # farther ahead than this is invisible to a human driver, who drives as if the road were clear. AVs are unaffected.
    sight: float = 0.0  # with J["link_fog"] (a mask from patch_links) only drivers on the masked links are limited
    # speed adaptation in fog (0 = off, read only when sight > 0): a human driver's desired speed v0 moves a share
    # fog_adapt of the way down to v_sd, the speed that stops within sight after a 1 s reaction at the driver's comfortable
    # braking b: v_sd = b (sqrt(1 + 2 sight / b) - 1). v0' = v0 - fog_adapt * max(v0 - v_sd, 0). 1 = full adaptation.
    fog_adapt: float = 0.0
    # a variable speed limit [m/s] (0 = off), read only when the jnp network carries a link mask J["link_vsl"]: on the
    # masked links this copy's limit is min(link_v, vsl) for every driver (AVs too), as a desired-speed cap and as the
    # entry speed of new arrivals. One compiled program can hold copies with and without it (a fog-triggered limit).
    vsl: float = 0.0
    # partial compliance with the variable limit (1 = every driver obeys; read only with J["link_vsl"]): a human driver
    # obeys with probability vsl_comply, drawn once per trip from a hash of (slot, trip start); one who does not keeps the
    # link's normal limit as a desired-speed cap. AVs always obey. Entry speeds of new arrivals keep the limit.
    vsl_comply: float = 1.0
    # who ignores the variable limit (read only with J["link_vsl"] and vsl_comply < 1): 0 = a random share (the hash draw
    # above), 1 = the fastest drivers: a human driver ignores when the quantile of its desired-speed factor,
    # u = clip((v0f - 0.9) / 0.3, 0, 1) (buses, v0f 0.85, count as slowest), is at least vsl_comply, so the top
    # 1 - vsl_comply of the speed distribution keeps the old limit.
    vsl_comply_fast: float = 0.0
    # sight at junction gap acceptance (0 = off, read only when sight > 0): a fogged human driver about to enter a junction
    # judges the gap only against cross traffic that is within `sight` of the junction; an arriving car farther away is
    # invisible and does not count as arriving (cars already in the box and drivers waiting at the line are still seen).
    sight_gap: float = 0.0
    # look twice in fog (0 = off, read only with sight_gap > 0 and sight > 0) [s]: a fogged human driver who must yield
    # (stop sign, left turn, right on red) accepts a gap only after standing at the line for gap_wait seconds; cars that
    # come into sight during the wait block the gap as usual. Drivers too fast to stop before the line are unaffected.
    gap_wait: float = 0.0
    # night: pedestrians are seen late (0 = off) [m]: a human driver sees a pedestrian on a crosswalk only within sight_ped
    # metres (low beams light the road ahead, cars carry their own lights, signals glow). A busy crosswalk farther away does
    # not stop or hold back the driver; inside sight_ped it does, as usual. AVs (lidar) are unaffected. Independent of sight.
    sight_ped: float = 0.0
    # street lights (0 = none; read only when sight_ped > 0 and the jnp network carries J["leg_lit"], bool [plans, legs]):
    # copy uses row lit_plan - 1. A lit crosswalk is seen as by day, from any distance. One compiled program can hold
    # copies with different lighting plans (see avlab.lights).
    lit_plan: float = 0.0
    # automatic emergency braking (0 = off): share of human-driven cars and vans that carry it, drawn once per vehicle from its
    # id (aeb_equipped). It takes over at the hardest braking the road allows when avoiding contact needs more than AEB["a_on"],
    # even if the driver is distracted. It always sees vehicles; it sees a pedestrian on a crosswalk only within aeb_ped metres
    # (0 = never, a system that is blind to pedestrians in the dark). Buses, bicycles and AVs do not carry it.
    p_aeb: float = 0.0
    aeb_ped: float = 40.0
    # missed pedestrians (0 = off, read only with p_aeb > 0): in each spell of aeb_miss_s seconds an equipped car fails to detect
    # a given crosswalk's (or street's) pedestrian with probability aeb_miss. The share of missed frames is aeb_miss whatever the spell;
    # aeb_miss_s = 0: one draw for the whole trip. While it misses it lets go of the brake, unless it remembers: a pedestrian
    # detected within the last aeb_hold_s seconds (at most AEB["hold_max"] steps) still counts as seen. See aeb_sees.
    aeb_miss: float = 0.0
    aeb_miss_s: float = 0.0
    aeb_hold_s: float = 0.0
    # false alarms (0 = off, read only with p_aeb > 0): how many per hour of driving an equipped car has. A false alarm is one step in which
    # emergency braking acts although nothing is there; the memory (aeb_hold_s) keeps it alive for that much longer. See aeb_false_alarm.
    aeb_false: float = 0.0
    aeb_false_s: float = 0.0  # how long one false detection lasts [s] (0 = one step, at most AEB["hold_max"] steps)
    # confirmation (0 = off: one detection is enough, and the memory may count one from before the pedestrian stepped out): emergency
    # braking acts on a pedestrian, or on a false detection, only when it was detected in at least aeb_confirm of the last
    # aeb_window steps (at most AEB["win_max"]). Only steps in which the pedestrian was there and within aeb_ped count. The memory
    # starts at the confirmation. aeb_confirm = 1 with aeb_window = 1 acts on every detection, but counts only those real steps.
    aeb_confirm: float = 0.0
    aeb_window: float = 3.0
    # reaction to a braking leader (0 = off: every follower sees the leader's speed one step late, whatever happens): a human driver
    # notices that the vehicle ahead has begun to brake harder than REACT["a_on"] only react_lead x st.react seconds after it began
    # (st.react: 0.7 to 1.5 s per driver). Until then they drive as if it had kept its speed. AVs and AEB are not delayed. A leader that
    # stands still for another reason (a wreck, a bus stop) is seen at once.
    react_lead: float = 0.0
    # pedestrians who cross away from the junctions (0 = off): attempts per km of link per hour, at a uniform place along the
    # middle 60 % of links of at least MID["min_len"] metres. The pedestrian walks from the kerb to the centre line (a two-way street is
    # two links, crossed one at a time) and steps out only if every car that is coming needs longer than the crossing time plus
    # mid_margin + U(-2, 2) seconds. A driver reacts st.react seconds after the pedestrian is in view (night: within sight_ped;
    # street lights stand at crosswalks and do not help here). Emergency braking sees them within aeb_ped, without that delay.
    mid_rate: float = 0.0
    mid_margin: float = 0.0  # 0: median accepted gap 2.8 s on a one-lane link
    # how that pedestrian judges a gap (read only with mid_rate > 0): 0 = by time, a car must be farther than v g for the gap g [s];
    # 1 = by distance, it must be farther than mid_vref g whatever its speed v, so a faster car leaves less time than they think.
    # Between 0 and 1 the assumed speed is v + mid_judge (mid_vref - v). mid_vref [m/s] is the speed they take for granted.
    mid_judge: float = 0.0
    mid_vref: float = 10.0
    # parked cars along the kerb (0 = none, read only with mid_rate > 0) [m]: that pedestrian steps out from between parked cars and sees an
    # approaching car only within mid_hide metres; one farther away is not waited for, and its driver (or emergency braking) sees the
    # pedestrian only once they have stepped out, as always. avlab.midhide.sight_line turns a length of kerb kept clear into this distance.
    mid_hide: float = 0.0
    # kerbs cleared of parked cars (0 = none, read only with mid_hide and when the network holds J["link_clear"], a bool [plans, links]):
    # copy uses row clear_plan - 1. On a cleared street nothing is hidden from that pedestrian. One compiled program can hold copies with
    # different plans (see avlab.clearkerb).
    clear_plan: float = 0.0
    # where people cross (0 = at the same rate on every metre, read only with mid_rate > 0 and when the network holds J["link_walk"], a
    # float [plans, links]): the copy multiplies mid_rate on each link by row walk_plan - 1 (see avlab.walkdemand, which makes it from shops).
    walk_plan: float = 0.0
    # common random numbers (0 = off, the stored default): 1 draws every per-vehicle uniform from a hash of (step, vehicle id,
    # stream) instead of from the vehicle's slot, so a vehicle keeps its dice when another world (a different policy, AV share
    # or risk knob) puts it in another slot; worlds that differ in one knob then differ by the fewest possible events.
    crn: float = 0.0
    # learned human car-following (0 = off, the stored default; needs set_learned_follower(params) before the simulator is built): a
    # human driver on a car-following gap takes the acceleration of the agent-token model of wm2 (leader variant, trained on Argoverse 2:
    # its mean plus learned_noise x its own predicted spread) instead of IDM's. Stop lines, parked and courtesy gaps stay IDM.
    learned: float = 0.0
    learned_noise: float = 1.0
    # sim-to-real patches (see realism/; all off by default, so stored results are unchanged):
    # bank: share of human car drivers whose (T, s0, amax, b) are a row of a trait table fitted to real car following (needs
    # set_trait_bank(table) before tracing); s0_scale multiplies everyone else's standstill gap; ou_sigma / ou_tau add a smooth,
    # per-driver acceleration residual with the covariance sigma^2 exp(-|dt| / tau) of an Ornstein-Uhlenbeck process, drawn without
    # state as random Fourier features (Bochner: a Cauchy spectrum of scale 1 / tau), so it costs no State field and keeps CRN pairing.
    bank: float = 0.0
    s0_scale: float = 1.0
    ou_sigma: float = 0.0
    ou_tau: float = 2.0
    # IDM+ (Schakel et al. 2010) for human drivers: a = amax min(1 - (v / v0)^4, 1 - (s* / s)^2) instead of the sum, so the equilibrium gap
    # is s* = s0 + v T at every speed; plain IDM inflates it by 1 / sqrt(1 - (v / v0)^4) as v nears v0 (urban followers then hang back).
    idm_plus: float = 0.0
    v0_scale: float = 1.0  # multiplies human drivers' desired-speed factor (urban drivers who want to go faster close up on leaders)
    amax_scale: float = 1.0  # multiplies human car drivers' maximum acceleration (real launches from a stop are harder than 1.2-2.0 m/s^2)


class Reward(NamedTuple):
    """RL reward weights per 0.2 s step (the corridor env's, rescaled from 0.1 s steps)."""
    progress: float = 0.02  # per metre
    idle: float = 0.05  # standing still with nothing to wait for (no stop target within 10 m, no car within 8 m)
    team: float = 0.01  # per m/s of the mean speed of every vehicle in the area (credit for keeping traffic moving)
    comfort: float = 0.001  # per (m/s^2)^2
    hard: float = 0.2  # per m/s^2 of braking beyond 3
    jerk: float = 0.00004  # per (m/s^3)^2
    headway: float = 0.1  # per second of time headway below 0.8 s
    speed: float = 0.1  # per m/s over the limit
    shield: float = 0.04  # per m/s^2 the safety envelope took off the command
    crash: float = -30.0
    red: float = -20.0
    near: float = -3.0  # entering a junction less than 2 s ahead of a car with priority
    # the barrier function as a teacher (0 by default): what it would have done, charged whether or not it is filtering
    barrier: float = 0.0  # per m/s^2 the barrier bound would take off the commanded acceleration
    inside: float = 0.0  # per metre inside the barrier (h < 0)
    veto: float = 0.0  # per junction entry or merge the barrier would have vetoed
    cruise: float = 0.0  # per m/s below the desired speed on open road (nothing within twice the stopping distance)


R = Reward()
SHIELD = "idm"  # the AV safety filter (read at trace time, like R): "idm" envelope (learned AVs), "cbf" barrier
#                 function (every AV), "off" (the raw policy)
CBF = dict(alpha=1.0, tau=0.5, d0=2.0, b=6.0, alpha_v=1.5, margin=1.5, a_go=1.6)  # barrier gains and assumptions

AEB = dict(a_on=5.0, a_off=1.0, range=60.0, d0=0.5, hold_max=5, win_max=5)  # emergency braking starts when avoiding contact d0 [m] short needs more than a_on
#             [m/s^2], and goes on until it needs less than a_off; range [m]: how far it sees vehicles


REACT = dict(a_on=3.0, v_min=1.0)  # Behaviour.react_lead: braking harder than a_on [m/s^2] from more than v_min [m/s] has to be noticed

MID = dict(min_len=60.0, lane=3.6, walk=1.3, side=0.45, view=80.0)  # mid-block crossings: shortest link [m], lane width [m], walking
#             speed [m/s], how deep in a lane a pedestrian must be to be struck [m], how far a driver looks by day [m]


def cbf_bound(g, v, vl, al, p=CBF):
    """Longitudinal control barrier function. h = g - d0 - tau v - (v^2 - vl^2) / 2b (room to stop behind an obstacle that
    itself brakes at b). Keeping hdot + alpha h >= 0, with hdot = (vl - v) + vl al / b - a (tau + v / b), bounds the
    acceleration: a <= ((vl - v) + vl al / b + alpha h) / (tau + v / b). No obstacle (g >= 1e8): no bound."""
    h = g - p["d0"] - p["tau"] * v - (v ** 2 - vl ** 2) / (2 * p["b"])
    a = ((vl - v) + vl * al / p["b"] + p["alpha"] * h) / (p["tau"] + v / p["b"])
    return jnp.where(g < 1e8, a, 99.0), h


class State(NamedTuple):
    key: jnp.ndarray
    t: jnp.ndarray
    alive: jnp.ndarray
    trk: jnp.ndarray
    s: jnp.ndarray
    v: jnp.ndarray
    dest: jnp.ndarray
    nxt: jnp.ndarray  # slot at the end of the current link (-1: the trip ends on this link)
    kind: jnp.ndarray
    v0f: jnp.ndarray
    T: jnp.ndarray
    amax: jnp.ndarray
    b: jnp.ndarray
    s0: jnp.ndarray
    length: jnp.ndarray
    runner: jnp.ndarray
    nolook: jnp.ndarray
    nosignal: jnp.ndarray
    aggr: jnp.ndarray
    av: jnp.ndarray
    react: jnp.ndarray
    dist_t: jnp.ndarray
    stop_t: jnp.ndarray  # stopped for a bus stop / delivery / breakdown [s left]
    park_s: jnp.ndarray  # where on this link the next planned stop is (-1 none)
    broken: jnp.ndarray
    wreck_t: jnp.ndarray  # crashed: a wreck for this many more seconds
    stopped: jnp.ndarray
    wait_t: jnp.ndarray
    red_t: jnp.ndarray
    ydec: jnp.ndarray
    ran_red: jnp.ndarray
    stuck_t: jnp.ndarray
    behind_t: jnp.ndarray  # how long stuck behind a stopped vehicle (then pass on the opposing lane)
    lc_t: jnp.ndarray  # lane-change cooldown
    t0: jnp.ndarray  # trip start
    acc: jnp.ndarray  # acceleration applied last step
    gsc: jnp.ndarray  # gap-acceptance scale (AVs: chosen by the policy; 1.25 = the rule-based AV)
    pulse_t: jnp.ndarray  # a human brake pulse left [s]
    uid: jnp.ndarray  # vehicle identity: the global index of the spawn attempt that created it (step * 24 + attempt)
    blind_t: jnp.ndarray  # AV perception fault left [s]: > 0 blackout, < 0 phantom obstacle
    ped_t: jnp.ndarray  # [legs] crossing time left
    ped_age: jnp.ndarray  # [legs] Behaviour.aeb_confirm: time since that pedestrian stepped out [s] (not kept when it is off)
    mid: jnp.ndarray  # [3, L] the mid-block pedestrian of each link: place [m], crossing time left [s] (0 = nobody), full crossing time [s]
    hard: jnp.ndarray  # [3, slots] Behaviour.react_lead: time since this vehicle began to brake hard [s] (0 = it did not), its speed then, ground lost since [m]
    link_vs: jnp.ndarray  # [L] sum of speeds (routing)
    link_n: jnp.ndarray
    m: jnp.ndarray


SS_METHOD = "scan"


def _ss(a, v):
    return jnp.searchsorted(a, v, method=SS_METHOD)


def patch_links(net, share, seed=0, weight="length"):
    """A boolean mask [L] marking a random set of links that covers `share` of the network's link length (weight "length")
    or of its links ("count"). Put it in the jnp network as J["link_patch"] to give those links friction x patch_friction,
    or as J["link_fog"] to limit Behaviour.sight to those links (fog banks)."""
    rng = np.random.default_rng(seed)
    L = len(net["link_len"])
    order = rng.permutation(L)
    w = np.asarray(net["link_len"], float)[order] if weight == "length" else np.ones(L)
    take = np.cumsum(w) <= share * w.sum() + 1e-9
    mask = np.zeros(L, bool)
    mask[order[take]] = True
    return mask


def to_jnp(net):
    return {k: jnp.asarray(v) for k, v in net.items()}


def reset(key, net, n_slots):
    z = jnp.zeros(n_slots)
    zi = jnp.zeros(n_slots, jnp.int32)
    zb = jnp.zeros(n_slots, bool)
    L = net["link_len"].shape[0]
    return State(key=key, t=jnp.zeros(()), alive=zb, trk=zi, s=z, v=z, dest=zi, nxt=zi, kind=zi, v0f=z + 1, T=z + 1.4,
                 amax=z + 1.5, b=z + 2.0, s0=z + 2.0, length=z + 4.6, runner=zb, nolook=zb, nosignal=zb, aggr=zb, av=zb,
                 react=z + 1.0, dist_t=z, stop_t=z, park_s=z - 1, broken=zb, wreck_t=z, stopped=zb, wait_t=z, red_t=z, ydec=zi,
                 ran_red=zb, stuck_t=z, behind_t=z, lc_t=z, t0=z, acc=z, gsc=z + 1.25, blind_t=z, pulse_t=z, uid=zi, ped_t=jnp.zeros(net["leg_node"].shape[0]), ped_age=jnp.zeros(net["leg_node"].shape[0]), mid=jnp.zeros((3, L)), hard=jnp.zeros((3, n_slots)),
                 link_vs=jnp.zeros(L), link_n=jnp.zeros(L), m=jnp.zeros(NM))


LEARNED = None  # parameters of wm2.model (read at trace time): set with set_learned_follower BEFORE building a Sim or tracing step


def set_learned_follower(params):
    global LEARNED
    changed = (LEARNED is None) != (params is None) or params is not None
    LEARNED = None if params is None else jax.tree.map(jnp.asarray, params)
    if changed:
        _clear_compiled()  # read at trace time, like BANK


BANK = None  # trait table [M, 4] (T, s0, amax, b), read at trace time: set with set_trait_bank BEFORE building a Sim or tracing step
OU_K = 8     # random Fourier features per driver for the smooth acceleration residual


def set_trait_bank(table):
    """BANK is read when step is traced, so every compiled function that traced it is stale after a change: clear JAX's caches
    (otherwise a run with the same shapes as an earlier one silently reuses the old bank)."""
    global BANK
    new = None if table is None else jnp.asarray(np.asarray(table, np.float32)[:, :4])
    changed = (BANK is None) != (new is None) or (new is not None and (BANK.shape != new.shape or not bool(jnp.all(BANK == new))))
    BANK = new
    if changed:
        _clear_compiled()


def _clear_compiled():
    jax.clear_caches()
    try:
        from nets import collect as _C
        _C._PMAPS.clear()
    except Exception:
        pass


def known_off(x):
    """True when a Behaviour field is known to be 0 in every copy while `step` is traced, so its code can be left out of the
    compiled program. A field that is itself an argument of the compiled function is unknown: False, and the code stays in (the
    result is the same either way, only slower)."""
    while isinstance(x, jax.core.Tracer):
        x = getattr(x, "val", None)  # vmap over a concrete array; other tracers hold no value
        if x is None:
            return False
    try:
        return not np.any(np.asarray(x))
    except Exception:
        return False


def ou_residual(uid, t, tau):
    """A unit-variance stationary process per driver with correlation exp(-|dt| / tau): sqrt(2 / K) sum_k cos(w_k t + phi_k), with
    w_k ~ Cauchy(0, 1 / tau) and phi_k ~ U(0, 2 pi) drawn from the driver's id, so a driver keeps their residual in every world."""
    c = jnp.uint32(0x5EED)
    out = 0.0
    for k in range(OU_K):
        w = jnp.tan(jnp.pi * (hash_uniform(c, uid, 40 + k) - 0.5)) / tau
        w = jnp.clip(w, -12.0, 12.0)                     # above the 0.2 s step's Nyquist frequency the tail only aliases
        out = out + jnp.cos(w * t + 2.0 * jnp.pi * hash_uniform(c, uid, 60 + k))
    return out * jnp.sqrt(2.0 / OU_K)


def learned_accel(params, v, prev_a, gap, v_lead, z, noise):
    """Longitudinal acceleration [m/s^2] from the wm2 leader-variant token model: self token (car, speed, last acceleration) and one
    neighbour token (the leader, ahead in lane). gap is the bumper gap; z a standard-normal draw per vehicle."""
    from wm2 import model as WM

    n = v.shape[0]
    S = jnp.zeros((n, 7)).at[:, 0].set(1.0).at[:, 4].set(v / 10.0).at[:, 5].set(jnp.clip(prev_a, -9.0, 5.0) / 3.0)
    NB = jnp.zeros((n, 1, 11)).at[:, 0, 0].set((gap + 4.5) / 20.0).at[:, 0, 2].set((v_lead - v) / 10.0).at[:, 0, 4].set(1.0).at[:, 0, 6].set(1.0)
    mu, ls = WM.apply(params, S, NB, jnp.ones((n, 1), bool))
    return 3.0 * mu[:, 0] + noise * 3.0 * jnp.exp(ls[:, 0]) * z


def _mix(x):
    """lowbias32 integer hash (Evensen's constants): uint32 -> uint32, a good avalanche for sequential inputs."""
    x = x ^ (x >> 16)
    x = x * jnp.uint32(0x7FEB352D)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(0x846CA68B)
    return x ^ (x >> 16)


def hash_uniform(seed, uid, stream):
    """U[0, 1) from (the step's seed, a vehicle id, a stream number): the same triple gives the same number in every world,
    whichever slot the vehicle sits in. 24 mantissa bits, so it is exactly representable in float32."""
    h = _mix(_mix(uid.astype(jnp.uint32) * jnp.uint32(0x9E3779B1) + jnp.uint32(stream) * jnp.uint32(0x85EBCA6B) + jnp.uint32(1)) ^ seed)
    return (h >> 8).astype(jnp.float32) * (1.0 / 16777216.0)


def hash_normal(seed, uid, stream):
    return jax.scipy.special.ndtri(jnp.clip(hash_uniform(seed, uid, stream), 1e-6, 1.0 - 1e-6))


def idm(v, v0, gap, vl, amax, b, T, s0):
    s_star = s0 + jnp.maximum(0.0, v * T + v * (v - vl) / (2.0 * jnp.sqrt(amax * b)))
    return amax * (1.0 - (v / jnp.maximum(v0, 0.1)) ** 4 - (s_star / jnp.maximum(gap, 0.1)) ** 2)


def idm_plus(v, v0, gap, vl, amax, b, T, s0):
    s_star = s0 + jnp.maximum(0.0, v * T + v * (v - vl) / (2.0 * jnp.sqrt(amax * b)))
    return amax * jnp.minimum(1.0 - (v / jnp.maximum(v0, 0.1)) ** 4, 1.0 - (s_star / jnp.maximum(gap, 0.1)) ** 2)


def aeb_equipped(uid, kind, av, p):
    """Which vehicles carry emergency braking (Behaviour.p_aeb): human-driven cars and vans, by a hash of the vehicle's id, so a
    vehicle that has it at share p has it at every larger share."""
    return ~av & ((kind == CAR) | (kind == VAN)) & (hash_uniform(jnp.uint32(0xAEB), uid, 80) < p)


def aeb_confirmed(det, hold, confirm, window):
    """The confirmation rule of emergency braking. det: list of [N] bool, det[j] = detected j steps ago, at least win_max + hold_max long.
    True if at least `confirm` of the last `window` steps were detections, now or at some step within the last `hold` seconds.
    confirm <= 0: one detection is enough."""
    need, win = jnp.where(confirm > 0, confirm, 1.0), jnp.where(confirm > 0, window, 1.0)

    def at(j):
        return sum(((i < win - 1e-4) & det[j + i]).astype(jnp.float32) for i in range(AEB["win_max"])) >= need - 1e-4
    on = at(0)
    if not known_off(hold):
        for j in range(1, AEB["hold_max"] + 1):
            on = on | ((j * DT <= hold + 1e-4) & at(j))
    return on


def aeb_sees(uid, target, t, p, spell, hold=0.0, confirm=0.0, window=3.0, in_view=None):
    """Does the emergency braking of vehicle uid detect the pedestrian at `target` (a crosswalk or link id) at time t? False with
    probability p, drawn once per (vehicle, target, spell of `spell` seconds); spell 0 = once for good. Spells start at a random
    phase per vehicle. With hold > 0 a detection up to `hold` seconds ago counts too. Draws come from a hash, so they cost no State
    field and touch no random stream. confirm, window: see aeb_confirmed; in_view [s]: for how long the pedestrian has been there and in
    range (read only when confirm > 0), so that a detection cannot be older than that."""
    phase = hash_uniform(jnp.uint32(0xAEB), uid, 81)
    place = target.astype(jnp.uint32) * jnp.uint32(0x9E3779B1)

    def now(t):
        k = jnp.where(spell > 0, jnp.floor(jnp.maximum(t, 0.0) / jnp.maximum(spell, 1e-3) + phase), 0.0).astype(jnp.uint32)
        return hash_uniform(_mix(_mix(k + jnp.uint32(0xAEB1)) ^ place), uid, 82) >= p
    if not known_off(confirm):
        return aeb_confirmed([now(t - j * DT) & ((confirm <= 0) | (j * DT <= in_view + 1e-3)) for j in range(AEB["win_max"] + AEB["hold_max"])],
                             hold, confirm, window)
    seen = now(t)
    if not known_off(hold):
        for j in range(1, AEB["hold_max"] + 1):
            seen = seen | ((j * DT <= hold + 1e-4) & now(t - j * DT))
    return seen


def aeb_false_alarm(uid, t, per_hour, hold=0.0, last=0.0, confirm=0.0, window=3.0):
    """Is a false alarm active in the emergency braking of vehicle uid at time t? Each step starts a false detection with probability
    per_hour * DT / 3600, independently; it lasts `last` seconds (0: one step). It is an alarm once confirmed (aeb_confirmed; confirm 0:
    at once), and the memory keeps it for `hold` more seconds. A hash of (vehicle, step) as in aeb_sees."""
    k = jnp.round(t / DT).astype(jnp.uint32)

    def starts(k):
        return hash_uniform(_mix(k + jnp.uint32(0xAEB2)), uid, 83) < per_hour * DT / 3600.0
    if known_off(last) and known_off(confirm):
        on = starts(k)
        if not known_off(hold):
            for j in range(1, AEB["hold_max"] + 1):
                on = on | ((j * DT <= hold + 1e-4) & starts(k - jnp.uint32(j)))
        return on
    n, more = AEB["win_max"] + AEB["hold_max"], 0 if known_off(last) else AEB["hold_max"] - 1
    st = [starts(k - jnp.uint32(j)) for j in range(n + more)]
    det = [functools.reduce(jnp.logical_or, [st[j + i] & (i * DT < last - 1e-4) for i in range(1, more + 1)], st[j]) for j in range(n)]
    return aeb_confirmed(det, hold, confirm, window)


def signal_state(net, t):
    """Per link: 0 red, 1 yellow, 2 green at its end (unsignalised: 2, stop sign: 0)."""
    nd = net["link_end"]
    cyc, g0 = net["node_cycle"][nd], net["node_g0"][nd]
    tau = jnp.mod(t + net["node_offset"][nd], cyc)
    s0 = jnp.where(tau < g0, 2, jnp.where(tau < g0 + 3, 1, 0))
    s1 = jnp.where((tau >= g0 + 5) & (tau < cyc - 5), 2, jnp.where((tau >= cyc - 5) & (tau < cyc - 2), 1, 0))
    ax = net["link_axis"]
    return jnp.where(ax == 0, s0, jnp.where(ax == 1, s1, jnp.where(net["link_stop"], 0, 2)))


def leg_walk(net, t):
    """Per crosswalk leg: pedestrians may start crossing in the 10 s WALK interval after their road's axis turns red;
    unsignalised legs: always."""
    nd = net["leg_node"]
    cyc, g0 = net["node_cycle"][nd], net["node_g0"][nd]
    tau = jnp.mod(t + net["node_offset"][nd], cyc)
    ax = net["leg_axis"]
    return jnp.where(ax == 0, (tau >= g0 + 3) & (tau < g0 + 13), jnp.where(ax == 1, (tau >= cyc - 2) | (tau < 8), True))


def trip_u(st):
    """A uniform in [0, 1) per vehicle, fixed for a trip: an integer hash of (slot index, trip start step)."""
    i = jnp.arange(st.t0.shape[0], dtype=jnp.uint32)
    h = i * jnp.uint32(2654435761) ^ (jnp.round(st.t0 / DT).astype(jnp.uint32) * jnp.uint32(2246822519))
    h = (h ^ (h >> 15)) * jnp.uint32(2246822507)
    h = (h ^ (h >> 13)) * jnp.uint32(3266489909)
    h = h ^ (h >> 16)
    return (h >> 8).astype(jnp.float32) / jnp.float32(1 << 24)


def step(st: State, net, beh: Behaviour, nh, diag=False, rl=None):
    """One step. With `rl = (policy_fn, key)` every AV is driven by `policy_fn(obs [N, OBS_DIM], key) -> (u [N, 2], aux)`
    (u[:, 0]: acceleration command in [-1, 1] -> [-8, 3] m/s^2, capped by the safety envelope; u[:, 1]: gap-acceptance
    scale for its next junction) and the step also returns the transition (obs, u, aux, reward, valid, done)."""
    N = st.alive.shape[0]
    L = net["link_len"].shape[0]
    Mv = net["mov_len"].shape[0]
    C = net["c_type"].shape[0]
    G = net["leg_node"].shape[0]
    big = 1e9
    key, k_u, k_n, k_c = jax.random.split(st.key, 4)
    u = jax.random.uniform(k_u, (8 * N + 3 * G + 17 * 24,))
    a_min = -9.0 * beh.friction  # the hardest braking the road allows
    link_v = net["link_v"]
    if "link_vsl" in net:  # variable speed limit on the masked links (Behaviour.vsl > 0); without the key nothing changes
        link_v = jnp.where(net["link_vsl"] & (beh.vsl > 0.0), jnp.minimum(link_v, beh.vsl), link_v)
    crn = beh.crn > 0.5
    no_crn = known_off(beh.crn)
    dice = lambda by_id, by_slot: by_slot if no_crn else jnp.where(crn, by_id(), by_slot)  # noqa: E731
    seed = jax.random.bits(jax.random.fold_in(st.key, 99), (), jnp.uint32)  # the step's seed: the key chain does not depend on the world
    u_lc, u_dist, u_dur, u_brk, u_misc, u_park, u_park2, u_pass = (
        dice(lambda: hash_uniform(seed, st.uid, i), u[i * N:(i + 1) * N]) for i in range(8))
    u_ped = u[8 * N:8 * N + 3 * G].reshape(3, G)
    u_sp = u[8 * N + 3 * G:].reshape(17, 24)
    bike = st.kind == BIKE
    alive = st.alive
    wreck = st.wreck_t > 0
    on_link = st.trk < 2 * L
    link = jnp.where(on_link, st.trk // 2, 0)
    lane = jnp.where(on_link, st.trk % 2, 0)
    mbox = jnp.where(on_link, 0, st.trk - 2 * L)
    if "link_patch" in net:  # friction that varies by street; a car in a junction box reads its approach link
        patched = net["link_patch"][jnp.where(on_link, link, net["mov_in"][mbox])]
        a_min = a_min * jnp.where(patched, beh.patch_friction, 1.0)
    nlanes = net["link_lanes"][link]
    slot_ok = (net["succ_mov"][link, 0, jnp.maximum(st.nxt, 0)] >= 0) | (net["succ_mov"][link, 1, jnp.maximum(st.nxt, 0)] >= 0)
    nxt_ok = (st.nxt >= 0) & slot_ok  # otherwise the trip ends on this link (destination, map edge, dead end)
    mv = jnp.where(on_link & nxt_ok, net["succ_mov"][link, lane, jnp.maximum(st.nxt, 0)], -1)
    mv_other = jnp.where(on_link & nxt_ok & (nlanes == 2), net["succ_mov"][link, 1 - lane, jnp.maximum(st.nxt, 0)], -1)
    finishing = on_link & ~nxt_ok
    in_box = alive & ~on_link
    tlen = jnp.where(on_link, net["link_len"][link], net["mov_len"][mbox])
    dist = tlen - st.s
    sig = signal_state(net, st.t)
    s_state = jnp.where(on_link, sig[link], 2)
    is_signal = net["link_axis"][link] >= 0
    stop_sign = net["link_stop"][link] & on_link
    turn = jnp.where(mv >= 0, net["mov_turn"][jnp.maximum(mv, 0)], 1)

    # ---- sort by (track, position): leaders, tails of tracks
    key_ = jnp.where(alive, st.trk * SCALE + jnp.clip((st.s * 8).astype(jnp.int32), 0, SCALE - 1), jnp.iinfo(jnp.int32).max)
    order = jnp.argsort(key_)
    sk = key_[order]
    rank = jnp.zeros(N, jnp.int32).at[order].set(jnp.arange(N))
    nxt_idx = order[jnp.minimum(rank + 1, N - 1)]
    same_lead = alive & (rank < N - 1) & alive[nxt_idx] & (st.trk[nxt_idx] == st.trk)
    lead = jnp.where(same_lead, nxt_idx, -1)

    T = 2 * L + Mv
    first_rank = jnp.full(T + 1, N, jnp.int32).at[jnp.where(alive, st.trk, T + 1)].min(rank, mode="drop")  # one scatter per step

    def tail_of(trk):
        """The rearmost vehicle on a track (index, or -1)."""
        r = first_rank[jnp.where(trk >= 0, trk, T)]
        return jnp.where(r < N, order[jnp.minimum(r, N - 1)], -1)

    def at_pos(trk, s):
        """(leader, follower) on track trk around position s."""
        i = _ss(sk, trk * SCALE + jnp.clip((s * 8).astype(jnp.int32), 0, SCALE - 1))
        jl = order[jnp.minimum(i, N - 1)]
        jf = order[jnp.maximum(i - 1, 0)]
        okl = (i < N) & alive[jl] & (st.trk[jl] == trk)
        okf = (i > 0) & alive[jf] & (st.trk[jf] == trk)
        return jnp.where(okl, jl, -1), jnp.where(okf, jf, -1)

    gap_same = jnp.where(lead >= 0, st.s[jnp.maximum(lead, 0)] - st.length[jnp.maximum(lead, 0)] - st.s, big)

    # ---- right of way: priority per move = 4 * approach + turn (through 2, right 1, left 0)
    sig_m = sig[net["mov_in"]]
    app_m = jnp.where(net["link_axis"][net["mov_in"]] >= 0, jnp.where(sig_m >= 1, 2, jnp.where(net["mov_turn"] == 2, 1, 0)),
                      jnp.where(net["link_stop"][net["mov_in"]], 1, 2))
    # stop-sign approaches are all equal (first to stop goes first); everything else is strictly ordered, so of two
    # conflicting movements one always yields (approach, then turn, then road class, then a fixed tie-break)
    tb = 0.05 * net["link_rank"][net["mov_in"]] + 1e-5 * (net["mov_in"] % 1000)
    pr_m = jnp.where(net["link_stop"][net["mov_in"]], 4.0, 4.0 * app_m + jnp.array([0.0, 2.0, 1.0])[net["mov_turn"]] + tb)
    pr_i = jnp.where(mv >= 0, pr_m[jnp.maximum(mv, 0)], 0)
    # yellow decided once at onset; late red runners
    red_t = jnp.where(on_link & (s_state == 0), st.red_t + DT, 0.0)
    late_runner = st.runner & (st.v > 4.0) & (red_t < beh.red_window) & is_signal
    go_y = ((st.v ** 2 / 6.0 >= dist - 0.5) & (dist / jnp.maximum(st.v, 0.5) < 2.6)) | (st.runner & (st.v > 4.0))
    ydec = jnp.where(on_link & (s_state == 1), jnp.where(st.ydec == 0, jnp.where(go_y, 2, 1), st.ydec), 0)
    # room after the box (don't block the box): the out-lane's last car, minus cars already in the box heading there
    out_trk = jnp.where(mv >= 0, 2 * net["mov_out"][jnp.maximum(mv, 0)] + net["mov_out_lane"][jnp.maximum(mv, 0)], -1)
    box_out = jnp.where(in_box, 2 * net["mov_out"][mbox] + net["mov_out_lane"][mbox], 2 * L)
    pending = jnp.zeros(2 * L).at[box_out].add(jnp.where(in_box, st.length + 2.0, 0.0), mode="drop")
    t_out = tail_of(out_trk)
    room = jnp.where(t_out >= 0, st.s[jnp.maximum(t_out, 0)] - st.length[jnp.maximum(t_out, 0)], net["link_len"][jnp.maximum(out_trk // 2, 0)])
    room = room - pending[jnp.maximum(out_trk, 0)]
    out_len = net["link_len"][jnp.maximum(out_trk // 2, 0)]
    room_ok = room > jnp.minimum(st.length + 2.0, out_len - 0.5)  # a very short link only has to be empty
    queued = on_link & (lead >= 0) & (gap_same < 8.0) & (st.v < 0.5) & (st.v[jnp.maximum(lead, 0)] < 0.5)
    waiting = on_link & (mv >= 0) & (dist < 3) & (st.v < 0.5)
    yielder = stop_sign | (turn == 0) | ((turn == 2) & (s_state == 0))
    wait_t = jnp.where(waiting & yielder & st.stopped, st.wait_t + DT, jnp.where(waiting, st.wait_t, 0.0))
    sneaking = is_signal & (turn == 0) & (s_state == 0) & (red_t < 1.6) & (dist < 3.0) & st.stopped & (st.v >= 0.5)
    coming = alive & on_link & (mv >= 0) & ~queued & ~(waiting & yielder) & (dist < 160) & ~((st.v < 0.5) & ~room_ok) & \
        (((s_state >= 1) & ~stop_sign & (ydec != 1)) | late_runner | sneaking)
    def t_at(d):
        return jnp.minimum((jnp.sqrt(st.v ** 2 + 3.0 * jnp.maximum(d, 0)) - st.v) / 1.5, d / jnp.maximum(st.v, 0.1))

    tarr_m = jnp.full(Mv, big).at[jnp.where(coming, mv, Mv)].min(t_at(dist), mode="drop")
    # Behaviour.sight_gap: the same arrival times, counting only cars within sight of the junction
    r_vis = jnp.where((beh.sight_gap > 0.0) & (beh.sight > 0.0), beh.sight, big)
    tvis_m = jnp.full(Mv, big).at[jnp.where(coming & (dist <= r_vis), mv, Mv)].min(t_at(dist), mode="drop")
    # look further upstream: cars in the box or on the link before, heading for a junction one link ahead
    up_m = jnp.where(on_link, jnp.maximum(mv, 0), mbox)
    up_ok = alive & (in_box | (on_link & (mv >= 0) & (s_state >= 1) & ~stop_sign & (st.v > 1.0)))
    B = net["mov_out"][up_m]
    lB = net["mov_out_lane"][up_m]
    dB = net["dest_link"][st.dest]
    slotB = nh[B, st.dest]
    m2 = jnp.where((B != dB) & (slotB >= 0), net["succ_mov"][B, jnp.minimum(lB, net["link_lanes"][B] - 1), jnp.maximum(slotB, 0)], -1)
    d2 = jnp.where(on_link, dist + net["mov_len"][up_m], dist) + net["link_len"][B]
    coming2 = up_ok & (m2 >= 0) & (d2 < 200) & (sig[B] >= 1) & ~net["link_stop"][B]
    tarr_m = tarr_m.at[jnp.where(coming2, m2, Mv)].min(t_at(d2), mode="drop")
    tvis_m = tvis_m.at[jnp.where(coming2 & (d2 <= r_vis), m2, Mv)].min(t_at(d2), mode="drop")
    # and one junction further (fast traffic through two closely spaced junctions)
    m2c = jnp.maximum(m2, 0)
    B2 = net["mov_out"][m2c]
    slot2 = nh[B2, st.dest]
    m3 = jnp.where((m2 >= 0) & (B2 != dB) & (slot2 >= 0),
                   net["succ_mov"][B2, jnp.minimum(net["mov_out_lane"][m2c], net["link_lanes"][B2] - 1), jnp.maximum(slot2, 0)], -1)
    d3 = d2 + net["mov_len"][m2c] + net["link_len"][B2]
    coming3 = coming2 & (m3 >= 0) & (d3 < 250) & (sig[B2] >= 1) & ~net["link_stop"][B2]
    tarr_m = tarr_m.at[jnp.where(coming3, m3, Mv)].min(t_at(d3), mode="drop")
    tvis_m = tvis_m.at[jnp.where(coming3 & (d3 <= r_vis), m3, Mv)].min(t_at(d3), mode="drop")
    wfirst_m = jnp.full(Mv, -1.0).at[jnp.where(waiting & yielder, mv, Mv)].max(wait_t, mode="drop")
    # box occupancy before / at each conflict point
    ci = net["mov_c"][mbox]  # [N, KC]
    cside = net["mov_side"][mbox]
    cs = net["mov_cs"][mbox]
    vb = in_box[:, None] & (ci >= 0)
    before = vb & (st.s[:, None] < cs + st.length[:, None] + 1.0)
    cidx = jnp.where(vb, ci * 2 + cside, 2 * C)
    occ_before = jnp.zeros(2 * C, bool).at[jnp.where(before, cidx, 2 * C)].max(True, mode="drop")
    # gap acceptance for the move I intend
    cj = net["mov_c"][jnp.maximum(mv, 0)]
    sj = net["mov_side"][jnp.maximum(mv, 0)]
    valid = (mv >= 0)[:, None] & (cj >= 0)
    other_m = net["c_mov"][jnp.maximum(cj, 0), 1 - sj]
    occ = occ_before[jnp.maximum(cj, 0) * 2 + 1 - sj]
    tcrit = (jnp.where(turn == 0, 4.5, 4.0) + jnp.where(stop_sign, 1.0, 0.0)) * jnp.where(st.aggr, 0.65, 1.0) * jnp.where(st.av, st.gsc, 1.0)
    higher = pr_m[other_m] > pr_i[:, None]
    equal = pr_m[other_m] == pr_i[:, None]
    fog_gap = (beh.sight_gap > 0.0) & (beh.sight > 0.0) & ~st.av
    if "link_fog" in net:
        fog_gap = fog_gap & net["link_fog"][jnp.where(on_link, link, net["mov_in"][mbox])]
    t_other = jnp.where(fog_gap[:, None], tvis_m[other_m], tarr_m[other_m])
    arriving = (higher | (equal & (other_m < mv[:, None]))) & (t_other < tcrit[:, None] + jnp.where(st.v[:, None] < 1.0, 1.0, 0.0))
    w_other = wfirst_m[other_m]
    first_other = (equal & (w_other >= 0) & ((w_other > wait_t[:, None]) | ((w_other == wait_t[:, None]) & (other_m < mv[:, None])))) | \
        (higher & (w_other >= 0))  # a higher-priority driver waiting at the line goes first
    gap_ok = ~(valid & (occ | arriving | first_other)).any(1)
    # Behaviour.gap_wait: a fogged yielder looks twice (stands at the line gap_wait s) before it accepts a gap
    gap_ok = gap_ok & ~((beh.gap_wait > 0.0) & fog_gap & yielder & (wait_t < beh.gap_wait))
    # crosswalks
    leg_in = net["link_leg_in"][link]
    leg_out = jnp.where(mv >= 0, net["link_leg_out"][net["mov_out"][jnp.maximum(mv, 0)]], -1)
    ped_on = st.ped_t > 0
    # Behaviour.sight_ped (night): a human driver sees a busy crosswalk only within sight_ped metres
    night = (beh.sight_ped > 0.0) & ~st.av
    d_out = dist + jnp.where(on_link & (mv >= 0), net["mov_len"][jnp.maximum(mv, 0)], 0.0)
    if "leg_lit" in net:  # street lights: a lit crosswalk is seen as by day; without the key nothing changes
        row = net["leg_lit"][jnp.maximum(jnp.asarray(beh.lit_plan, jnp.int32) - 1, 0)] & (beh.lit_plan > 0.5)
        lit_leg = lambda leg: row[jnp.maximum(leg, 0)]  # noqa: E731
    else:
        lit_leg = lambda leg: False  # noqa: E731
    cw_in_seen = ~night | (dist <= beh.sight_ped) | lit_leg(leg_in)
    cw_out_seen = ~night | (d_out <= beh.sight_ped) | lit_leg(leg_out)
    cw_busy = (on_link & (leg_in >= 0) & ped_on[jnp.maximum(leg_in, 0)] & cw_in_seen) | \
        ((leg_out >= 0) & ped_on[jnp.maximum(leg_out, 0)] & cw_out_seen)
    # entering the box
    stopped = st.stopped | (on_link & (dist < 3) & (st.v < 0.5))
    sneak = is_signal & (turn == 0) & (s_state == 0) & (red_t < 1.6) & (dist < 3.0) & stopped  # left turner clears at the change
    sig_ok = (s_state == 2) | ((s_state == 1) & (ydec == 2)) | late_runner | sneak | \
        ((turn == 2) & is_signal & (s_state == 0) & stopped) | (stop_sign & stopped & (wait_t >= st.react))
    sig_ok = jnp.where(stop_sign | is_signal, sig_ok, True)
    look_ok = (gap_ok & ~cw_busy) | st.nolook
    can_stop = (st.v ** 2 / (2 * jnp.minimum(4.0, -a_min)) < dist) | (st.v < 2.0)  # committed only when too fast to stop before the line
    enter = on_link & (mv >= 0) & sig_ok & room_ok & (look_ok | ~can_stop)
    # junction barrier (cbf): an AV enters only if it clears the box `margin` s before any car with priority arrives,
    # h_j = t_arrive(priority) - t_clear - margin >= 0, and no conflict point of its path is occupied
    tmin_hi = jnp.where(valid & higher, tarr_m[other_m], big).min(1)
    veto_j = jnp.zeros(N, bool)
    d_clear = dist + net["mov_len"][jnp.maximum(mv, 0)] + st.length
    t_clear = jnp.minimum(d_clear / jnp.maximum(st.v, 0.5), (jnp.sqrt(st.v ** 2 + 2 * CBF["a_go"] * d_clear) - st.v) / CBF["a_go"])
    h_junc = jnp.where(on_link & (mv >= 0) & (dist < 60), jnp.minimum(tmin_hi, 10.0) - t_clear - CBF["margin"], 5.0)
    if SHIELD == "cbf":
        veto_j = st.av & enter & can_stop & ((tmin_hi < t_clear + CBF["margin"]) | (valid & occ).any(1) | cw_busy)
        enter = enter & ~veto_j
    line_stop = on_link & ~finishing & ~enter & (dist < 80)

    # ---- adversarial aim (off at adv_* = 1): hazards of human mistakes, concentrated on the humans next to an AV
    def aimed_hazard(elig, aim, mult):
        """Per-vehicle factor on a hazard: `mult` where aimed; with adv_budget the others are lowered so that the expected
        number of events stays the same (when the aimed alone would exceed it, their factor is capped too)."""
        n_e, n_a = elig.sum(), (elig & aim).sum()
        mult = jnp.where(beh.adv_budget > 0.5, jnp.minimum(mult, n_e / jnp.maximum(n_a, 1)), mult)
        rest = jnp.where(beh.adv_budget > 0.5, jnp.clip((n_e - mult * n_a) / jnp.maximum(n_e - n_a, 1), 0.0, 1.0), 1.0)
        return jnp.where(elig & aim, mult, rest)
    lead_c0 = jnp.maximum(lead, 0)
    behind_av = (lead >= 0) & st.av[lead_c0]
    f_dist = aimed_hazard(~st.av & alive & (st.dist_t <= 0), behind_av, beh.adv_dist)
    # ---- distraction
    start = (u_dist < beh.distract_rate * DT * f_dist) & (st.dist_t <= 0) & ~st.av & alive
    dist_t = jnp.where(start, 1.5 + 1.5 * u_dur, jnp.maximum(st.dist_t - DT, 0.0))
    distracted = dist_t > 0

    # ---- zipper merge: the driver in the other lane next to a car that must merge holds back to let it in
    must_lc0 = on_link & nxt_ok & (mv < 0) & (mv_other >= 0) & (dist < 60) & (st.s > 12.0)
    _, f_m = at_pos(2 * link + 1 - lane, st.s)
    polite = must_lc0 & (f_m >= 0) & ~st.aggr[jnp.maximum(f_m, 0)] & (st.v < 3.0)
    cg = st.s - st.length - st.s[jnp.maximum(f_m, 0)]
    court_gap = jnp.full(N, big).at[jnp.where(polite & (cg > 0.5), f_m, N)].min(cg, mode="drop")
    court_v = jnp.zeros(N).at[jnp.where(polite & (cg > 0.5), f_m, N)].set(st.v, mode="drop")

    # ---- longitudinal control
    nxt_trk = jnp.where(on_link, jnp.where(enter, 2 * L + mv, -1), box_out)
    nxt_trk = jnp.where(in_box | enter, nxt_trk, -1)
    t_n = tail_of(nxt_trk)
    gap_next = jnp.where(t_n >= 0, dist + st.s[jnp.maximum(t_n, 0)] - st.length[jnp.maximum(t_n, 0)], big)
    # the track after that (across a short link or box): link -> box -> out-link lane; box -> link -> its next box
    nt_len = jnp.where(on_link, net["mov_len"][jnp.maximum(mv, 0)], net["link_len"][B])
    nxt2 = jnp.where(on_link, 2 * net["mov_out"][jnp.maximum(mv, 0)] + net["mov_out_lane"][jnp.maximum(mv, 0)], jnp.where(m2 >= 0, 2 * L + m2, -1))
    nxt2 = jnp.where((nxt_trk >= 0) & (t_n < 0) & (dist + nt_len < 60.0), nxt2, -1)
    t_n2 = tail_of(nxt2)
    gap_next = jnp.where(t_n2 >= 0, dist + nt_len + st.s[jnp.maximum(t_n2, 0)] - st.length[jnp.maximum(t_n2, 0)], gap_next)
    t_n = jnp.where(t_n >= 0, t_n, t_n2)
    lead_any = jnp.where(lead >= 0, lead, t_n)
    gap_lead = jnp.where(lead >= 0, gap_same, gap_next)
    v_lead = jnp.where(lead_any >= 0, st.v[jnp.maximum(lead_any, 0)], 0.0)
    out_cw = in_box & ped_on[jnp.maximum(net["link_leg_out"][net["mov_out"][mbox]], 0)] & (net["link_leg_out"][net["mov_out"][mbox]] >= 0) & \
        (~night | (dist <= beh.sight_ped) | lit_leg(net["link_leg_out"][net["mov_out"][mbox]]))
    stop_gap = jnp.where(line_stop | (out_cw & ~st.nolook), dist - 0.5 + st.s0, big)  # IDM keeps s0: stop 0.5 m short
    park_gap = jnp.where(on_link & (st.park_s >= 0) & (st.park_s > st.s - 1.0), st.park_s - st.s + st.s0, big)
    # a crosswalk in use at the end of the next link (seen across a box or a short link)
    legB = net["link_leg_in"][B]
    ped2 = alive & (in_box | (on_link & (mv >= 0))) & (legB >= 0) & ped_on[jnp.maximum(legB, 0)] & ~st.nolook & (d2 < 80) & \
        (~night | (d2 <= beh.sight_ped) | lit_leg(legB))
    ped2_gap = jnp.where(ped2, d2 - 0.5 + st.s0, big)
    stop_gap = jnp.minimum(stop_gap, ped2_gap)
    mid_off = known_off(beh.mid_rate)
    if not mid_off:  # pedestrians away from the junctions: on this link, or on the next one (seen across the box)
        mx, m_left, m_dur = st.mid
        y_mid = (m_dur - m_left) * MID["walk"]  # how far from the kerb
        far_edge = (nlanes - lane) * MID["lane"]  # of this car's lane, from the kerb (lane 0 is next to the centre line)
        in_way = on_link & (m_left[link] > 0) & (mx[link] > st.s) & (y_mid[link] < far_edge - MID["side"])
        in_way2 = (in_box | (on_link & (mv >= 0))) & (m_left[B] > 0)
        d_b = d2 - net["link_len"][B]  # to the start of the next link
        d_mid = jnp.where(in_way, mx[link] - st.s, jnp.where(in_way2, d_b + mx[B], big))
        l_mid = jnp.where(in_way, link, B)
        reach = jnp.where(night, jnp.minimum(beh.sight_ped, MID["view"]), MID["view"])
        aware = (m_dur[l_mid] - m_left[l_mid] >= st.react) & (d_mid <= reach - jnp.where(st.acc < -1.0, 0.0, st.v * st.react))
        stop_gap = jnp.minimum(stop_gap, jnp.where(alive & aware & ~st.nolook, d_mid - 0.5 + st.s0, big))
    gap_lead_c = jnp.minimum(gap_lead, court_gap)
    v_lead = jnp.where(court_gap < gap_lead, court_v, v_lead)
    if not known_off(beh.react_lead):  # a human who has not noticed yet that the leader brakes: its speed and place had it not braked
        bt, bv, bd = st.hard[:, jnp.maximum(lead_any, 0)]
        late = ~st.av & (lead_any >= 0) & (court_gap >= gap_lead) & (bt > 0) & (bt < beh.react_lead * st.react - 1e-3)
        gap_lead_c, v_lead = jnp.where(late, gap_lead_c + bd, gap_lead_c), jnp.where(late, bv, v_lead)
    g_eff = jnp.minimum(jnp.minimum(gap_lead_c, stop_gap), park_gap)
    vl_eff = jnp.where(jnp.minimum(stop_gap, park_gap) < gap_lead_c, 0.0, v_lead)
    vlim = jnp.where(on_link, link_v[link], net["mov_cap"][mbox])
    if "link_vsl" in net:  # drivers who ignore the variable limit (Behaviour.vsl_comply < 1) keep the normal limit
        u_c = jnp.where(beh.vsl_comply_fast > 0.5, jnp.clip((st.v0f - 0.9) / 0.3, 0.0, 0.9999), trip_u(st))
        vlim = jnp.where(on_link & ~st.av & (u_c >= beh.vsl_comply), net["link_v"][link], vlim)
    cap_next = jnp.where(mv >= 0, net["mov_cap"][jnp.maximum(mv, 0)], 99.0)
    slow_in = jnp.where(yielder, 0.2, 0.35)  # drivers who will have to yield approach slowly
    v0 = jnp.minimum(vlim * st.v0f, jnp.where(on_link, cap_next + slow_in * jnp.maximum(dist, 0.0), 99.0))
    v0 = jnp.where(in_box, jnp.minimum(net["mov_cap"][mbox], vlim * st.v0f), v0)
    v0 = jnp.where(bike, jnp.minimum(v0, 5.5), v0)  # cyclists ride at ~20 km/h
    # human drivers with limited sight (beh.sight > 0) do not see what lies farther than beh.sight
    # (hiding is monotone, so hiding the nearest of leader / stop target / parked van equals hiding each; vl_eff only
    # matters when something is seen, and then it is unchanged)
    fog_here = (beh.sight > 0.0) & ~st.av
    if "link_fog" in net:  # fog banks: sight is limited only on fogged links (a car in a junction box reads its approach link)
        fog_here = fog_here & net["link_fog"][jnp.where(on_link, link, net["mov_in"][mbox])]
    g_eff = jnp.where(fog_here & (g_eff > beh.sight), big, g_eff)
    # ... and with beh.fog_adapt > 0 they slow toward the speed that stops within sight (reaction 1 s, braking st.b)
    v_sd = st.b * (jnp.sqrt(1.0 + 2.0 * beh.sight / st.b) - 1.0)
    v0 = jnp.where((beh.fog_adapt > 0.0) & fog_here, v0 - beh.fog_adapt * jnp.maximum(v0 - v_sd, 0.0), v0)
    # what AVs perceive: gaps with multiplicative sensor noise
    nz = 1.0 + beh.perception_noise * jnp.clip(dice(lambda: hash_normal(seed, st.uid, 11), jax.random.normal(k_n, (N,))), -3.0, 3.0)

    kb = jax.random.fold_in(st.key, 7)  # a separate stream: switching the faults on does not change the rest of the run
    u_b = dice(lambda: jnp.stack([hash_uniform(seed, st.uid, 12 + i) for i in range(3)]), jax.random.uniform(kb, (3, N)))
    p_f = beh.p_blind + beh.p_ghost
    f_start = st.av & alive & (st.blind_t == 0) & (u_b[0] < p_f * DT)
    f_dur = 0.6 + 1.4 * u_b[2]
    f_new = jnp.where(u_b[1] * p_f < beh.p_ghost, -f_dur, f_dur)
    blind_t = jnp.where(f_start, f_new, jnp.sign(st.blind_t) * jnp.maximum(jnp.abs(st.blind_t) - DT, 0.0))
    blind, ghost = st.av & (st.blind_t > 0), st.av & (st.blind_t < 0)

    def seen(g):
        return jnp.where(blind, big, jnp.where(st.av & (g < 1e8), g * nz, g))
    g_eff = seen(g_eff)
    vl_eff = jnp.where(ghost & (g_eff > 12.0), 0.0, vl_eff)
    g_eff = jnp.where(ghost, jnp.minimum(g_eff, 12.0), g_eff)
    acc = jnp.where(g_eff < 1e8, idm(st.v, v0, g_eff, vl_eff, st.amax, st.b, st.T, st.s0), st.amax * (1 - (st.v / jnp.maximum(v0, 0.1)) ** 4))
    if not known_off(beh.idm_plus):
        acc_p = jnp.where(g_eff < 1e8, idm_plus(st.v, v0, g_eff, vl_eff, st.amax, st.b, st.T, st.s0), st.amax * (1 - (st.v / jnp.maximum(v0, 0.1)) ** 4))
        acc = jnp.where((beh.idm_plus > 0.5) & ~st.av, acc_p, acc)
    if LEARNED is not None:
        z_l = jnp.where(crn, hash_normal(seed, st.uid, 13), jax.random.normal(jax.random.fold_in(st.key, 13), (N,)))
        a_l = learned_accel(LEARNED, st.v, st.acc, jnp.minimum(gap_lead_c, 1e3), v_lead, z_l, beh.learned_noise)
        use = ((beh.learned > 0.5) & alive & ~st.av & (st.kind == CAR) & (gap_lead_c < 1e8) & (gap_lead_c <= jnp.minimum(stop_gap, park_gap))
               & ((st.v > 0.5) | (v_lead > 0.5)))
        acc = jnp.where(use, jnp.minimum(a_l, st.amax * 1.5), acc)
    acc = jnp.clip(acc, a_min, st.amax)
    acc = jnp.where(distracted, 0.0, acc)  # no reaction
    human_drv = alive & ~st.av & ~wreck
    pulse_start = human_drv & (st.pulse_t <= 0) & (st.v > 3.0) & (dice(lambda: hash_uniform(seed, st.uid, 8), jax.random.uniform(jax.random.fold_in(st.key, 11), (N,))) < beh.pulse_rate * DT)
    pulse_t = jnp.where(pulse_start, 1.0, jnp.maximum(st.pulse_t - DT, 0.0))
    acc = jnp.where(human_drv, acc + beh.accel_noise * dice(lambda: hash_normal(seed, st.uid, 9), jax.random.normal(jax.random.fold_in(st.key, 10), (N,))), acc)
    if not known_off(beh.ou_sigma):
        acc = jnp.where(human_drv & ~distracted, acc + beh.ou_sigma * ou_residual(st.uid, st.t, jnp.maximum(beh.ou_tau, 0.05)), acc)
    acc = jnp.where(human_drv & (pulse_t > 0), jnp.minimum(acc, -beh.pulse_a), acc)
    acc = jnp.clip(acc, a_min, st.amax)
    halted = (st.stop_t > 0) | wreck
    # ---- the AV: the rule-based driver or a policy, under the safety filter
    g_stop = seen(jnp.minimum(stop_gap, park_gap))
    g_stop = jnp.where(ghost, jnp.minimum(g_stop, 12.0), g_stop)
    gap_lead_c = seen(gap_lead_c)
    # committed to a yellow (decided "go" at onset): hold speed rather than brake toward the limit, or the time the decision
    # counted on is lost and the AV meets the red short of the line (the dilemma zone; tests/test_xnet_rl full-throttle case)
    y_commit = on_link & (s_state == 1) & (ydec == 2)
    v_term = jnp.where(y_commit, jnp.maximum(1.5 * (v0 - st.v), 0.0), jnp.maximum(1.5 * (v0 - st.v), -2.0))
    shield = jnp.minimum(jnp.minimum(jnp.where(g_stop < 1e8, idm(st.v, jnp.maximum(v0, 1.0), g_stop, 0.0, 2.0, 3.0, 0.5, st.s0), 99.0),
                                     jnp.where(gap_lead_c < 1e8, idm(st.v, jnp.maximum(v0, 1.0), gap_lead_c, jnp.maximum(v_lead, 0.0), 2.0, 3.0, 0.6, 2.0), 99.0)),
                         v_term)
    # control barrier function: the stop target (line, crosswalk, parked / broken-down / crashed vehicle), the leader
    # (braking like it is braking now), and the speed limit (h_v = v0 - v)
    a_lead = jnp.where(lead_any >= 0, st.acc[jnp.maximum(lead_any, 0)], 0.0)
    b_stop, h_stop = cbf_bound(g_stop, st.v, 0.0, 0.0)
    b_lead, h_lead = cbf_bound(gap_lead_c, st.v, jnp.maximum(v_lead, 0.0), a_lead)
    barrier = jnp.minimum(jnp.minimum(b_stop, b_lead), jnp.where(y_commit, jnp.maximum(CBF["alpha_v"] * (v0 - st.v), 0.0), CBF["alpha_v"] * (v0 - st.v)))
    filt = barrier if SHIELD == "cbf" else shield
    av_ctl = alive & st.av & ~wreck
    gsc = st.gsc
    shield_cut = jnp.zeros(N)
    if rl is not None or diag:  # the AV observation (28 features): the policy's input; with diag it is returned for risk models
        obs = jnp.stack([
            st.v / 15.0, st.acc / 3.0, vlim / 15.0, v0 / 15.0, jnp.clip(dist / 100.0, -0.1, 3.0), on_link.astype(jnp.float32),
            (g_stop < 1e8).astype(jnp.float32), jnp.clip(jnp.where(g_stop < 1e8, g_stop, 300.0) / 100.0, 0.0, 3.0),
            (gap_lead_c < 1e8).astype(jnp.float32), jnp.clip(jnp.where(gap_lead_c < 1e8, gap_lead_c, 150.0) / 50.0, -0.1, 3.0),
            v_lead / 15.0, jnp.clip((st.v - v_lead) / 10.0, -2.0, 2.0) * (gap_lead_c < 1e8),
            ((s_state == 0) & is_signal).astype(jnp.float32), ((s_state == 1) & is_signal).astype(jnp.float32),
            stop_sign.astype(jnp.float32), (yielder & on_link).astype(jnp.float32), jnp.clip(cap_next, 0.0, 15.0) / 15.0,
            (gap_ok & (mv >= 0)).astype(jnp.float32), (room_ok & (mv >= 0)).astype(jnp.float32), cw_busy.astype(jnp.float32),
            jnp.clip(tmin_hi / 10.0, 0.0, 1.0), must_lc0.astype(jnp.float32), jnp.clip(wait_t / 10.0, 0.0, 2.0),
            enter.astype(jnp.float32),
            jnp.clip(st.v ** 2 / (2.0 * jnp.maximum(jnp.where(g_stop < 1e8, g_stop - st.s0, 300.0), 0.5)) / 8.0, 0.0, 2.0),
            jnp.clip(jnp.maximum(st.v - v_lead, 0.0) ** 2 / (2.0 * jnp.maximum(gap_lead_c - 2.0, 0.5)) / 8.0, 0.0, 2.0) * (gap_lead_c < 1e8),
            jnp.clip(gap_lead_c / jnp.maximum(st.v, 1.0) / 3.0, 0.0, 2.0) * (gap_lead_c < 1e8),
            (st.gsc - 1.15) / 0.35,
        ], axis=1).astype(jnp.float32)
    if rl is not None:
        policy_fn, pkey = rl[0], rl[1]  # rl[2] (optional): the policy also takes the mask of AV rows
        a_rule = acc  # what the rule-based driver would do (for behaviour cloning)
        u_pol, aux = policy_fn(obs, pkey, av_ctl) if len(rl) > 2 and rl[2] else policy_fn(obs, pkey)
        u0 = jnp.clip(u_pol[:, 0], -1.0, 1.0)
        a_cmd = jnp.where(u0 >= 0.0, 3.0 * u0, 8.0 * u0)
        gsc = jnp.where(st.av, 1.15 + 0.35 * jnp.tanh(u_pol[:, 1]), st.gsc)
    else:
        a_cmd = acc
    if rl is not None or SHIELD == "cbf":
        shield_cut = jnp.where(av_ctl, a_cmd - jnp.maximum(jnp.minimum(a_cmd, filt), a_min), 0.0)  # what the filter takes off
        a_av = jnp.maximum(jnp.minimum(a_cmd, filt) if SHIELD != "off" else a_cmd, a_min)
        acc = jnp.where(av_ctl & ~halted, a_av, acc)
    aeb_on = jnp.zeros(N, bool)
    if not known_off(beh.p_aeb):  # automatic emergency braking: the deceleration that still avoids contact, v^2 / (2 d)
        v_l = jnp.where(lead_any >= 0, st.v[jnp.maximum(lead_any, 0)], 0.0)
        need = jnp.where(gap_lead < AEB["range"], jnp.maximum(st.v - v_l, 0.0) ** 2 / (2.0 * jnp.maximum(gap_lead - AEB["d0"], 0.1)), 0.0)
        leg_x = net["link_leg_out"][net["mov_out"][mbox]]
        no_conf = known_off(beh.aeb_confirm)
        no_miss = known_off(beh.aeb_miss) and no_conf

        def sees(target, d, age):  # age [s]: since the pedestrian stepped out; in range for about (aeb_ped - d) / v seconds
            view = None if no_conf else jnp.minimum(age, (beh.aeb_ped - d) / jnp.maximum(st.v, 0.1))
            return aeb_sees(st.uid, target, st.t, beh.aeb_miss, beh.aeb_miss_s, beh.aeb_hold_s, beh.aeb_confirm, beh.aeb_window, view)
        for d_p, leg_p, ok_p in ((dist, leg_in, on_link & (mv >= 0)), (d_out, leg_out, on_link & (mv >= 0) & enter), (dist, leg_x, in_box),
                                 (d2, legB, in_box | (on_link & (mv >= 0) & enter))):
            busy = ok_p & (leg_p >= 0) & ped_on[jnp.maximum(leg_p, 0)] & (d_p <= beh.aeb_ped)
            if not no_miss:
                busy = busy & sees(leg_p, d_p, st.ped_age[jnp.maximum(leg_p, 0)])
            need = jnp.maximum(need, jnp.where(busy, st.v ** 2 / (2.0 * jnp.maximum(d_p - AEB["d0"], 0.1)), 0.0))
        if not mid_off:
            see_m = d_mid <= beh.aeb_ped
            if not no_miss:
                see_m = see_m & sees(G + l_mid, d_mid, (m_dur - m_left)[l_mid])
            need = jnp.maximum(need, jnp.where(see_m, st.v ** 2 / (2.0 * jnp.maximum(d_mid - AEB["d0"], 0.1)), 0.0))
        braking = st.acc < -AEB["a_on"]  # already in emergency braking: keep on until a_off
        aeb_on = need > jnp.where(braking, AEB["a_off"], AEB["a_on"])
        if not known_off(beh.aeb_false):
            aeb_on = aeb_on | aeb_false_alarm(st.uid, st.t, beh.aeb_false, beh.aeb_hold_s, beh.aeb_false_s, beh.aeb_confirm, beh.aeb_window)
        aeb_on = aeb_equipped(st.uid, st.kind, st.av, beh.p_aeb) & alive & ~halted & (st.v > 0.5) & aeb_on
        acc = jnp.where(aeb_on, a_min, acc)
    acc = jnp.where(halted, a_min, acc)
    v_new = jnp.maximum(st.v + acc * DT, 0.0)
    s_new = st.s + 0.5 * (st.v + v_new) * DT
    v_new, s_new = jnp.where(alive, v_new, 0.0), jnp.where(alive, s_new, 0.0)
    # a car that may not enter and is not crossing stays before the line
    # (only if it physically could stop there: too fast for the road's hardest braking, it overruns into the junction)
    stoppable = (st.v ** 2 / (2 * -a_min) <= dist + 1.0) | (tlen < 20.0)  # < 20 m: a split junction, held as one
    hold = on_link & ~finishing & ((~enter & ~distracted & stoppable) | (mv < 0))
    s_new = jnp.where(hold & (s_new > tlen - 0.05), tlen - 0.05, s_new)
    v_new = jnp.where(hold & (s_new >= tlen - 0.05), 0.0, v_new)

    # ---- planned stops (bus stop, delivery double-parking) and breakdowns
    arrive_park = on_link & (st.park_s >= 0) & (s_new >= st.park_s - 1.5) & (v_new < 1.0)
    stop_t = jnp.where(arrive_park, jnp.where(st.kind == BUS, 15 + 20 * u_park, 60 + 120 * u_park), jnp.maximum(st.stop_t - DT, 0.0))
    park_s = jnp.where(arrive_park, -1.0, st.park_s)
    av_behind = jnp.zeros(N, bool).at[jnp.where(st.av & (lead >= 0), lead, N)].set(True, mode="drop")  # an AV right behind
    f_brk = aimed_hazard(alive & on_link & (st.v > 1) & (st.kind != BUS), av_behind, beh.adv_brk)
    brk = alive & on_link & (st.v > 1) & (u_brk < beh.breakdown_rate * DT * f_brk) & (st.kind != BUS)
    stop_t = jnp.where(brk, 300 + 600 * u_park2, stop_t)
    broken = (st.broken | brk) & (stop_t > 0)

    # ---- lane changes (two-lane links)
    must_lc = on_link & nxt_ok & (mv < 0) & (mv_other >= 0)
    lead_c = jnp.maximum(lead, 0)
    blocked_ahead = (lead >= 0) & ((st.stop_t[lead_c] > 0) | (st.wreck_t[lead_c] > 0)) & (gap_same < 30)
    slow_ahead = (lead >= 0) & (gap_same < 25) & (st.v[lead_c] < 0.6 * vlim * st.v0f) & (vlim * st.v0f - st.v[lead_c] > 3)
    other_fine = (mv_other >= 0) | finishing | (dist > 80)
    early_ok = (st.s > 12.0) | (must_lc & (pending[jnp.minimum(2 * link + 1 - lane, 2 * L - 1)] == 0) & (st.s > 1.0))
    want = on_link & (nlanes == 2) & alive & ~halted & (~bike | must_lc) & (st.lc_t <= 0) & early_ok & \
        (must_lc | ((blocked_ahead | (slow_ahead & ~queued)) & other_fine & (dist > 15)))
    tgt = 2 * link + 1 - lane
    l_t, f_t = at_pos(tgt, s_new)
    lt_, ft_ = jnp.maximum(l_t, 0), jnp.maximum(f_t, 0)
    src_trk = jnp.where(in_box, 2 * net["mov_in"][mbox] + net["mov_lane"][mbox], 2 * L)
    end_rear = jnp.full(2 * L, big).at[src_trk].min(st.s - st.length, mode="drop")  # < 0: a car still overhangs the lane end
    gf = jnp.where(l_t >= 0, s_new[lt_] - st.length[lt_] - s_new, jnp.minimum(big, tlen - s_new + end_rear[jnp.minimum(tgt, 2 * L - 1)]))
    gb = jnp.where(f_t >= 0, s_new - st.length - s_new[ft_], big)
    v_ahead = jnp.where(l_t >= 0, v_new[lt_], v_new)
    v_back = jnp.where(f_t >= 0, v_new[ft_], 0.0)
    zipper = jnp.where(must_lc & (dist < 40), 0.5, 1.0)  # near the end of a lane, drivers let one in
    squeeze = ~st.av & (f_t >= 0) & st.av[ft_]  # a human cutting in right in front of an AV
    fac = jnp.where(st.nosignal, 0.5, 1.0) * zipper * jnp.where(st.aggr, 0.8, 1.0) * jnp.where(st.av, gsc / 1.25, 1.0) / jnp.where(squeeze, beh.adv_cut, 1.0)
    need_f = 2.0 + 0.3 * v_new + jnp.maximum(v_new - v_ahead, 0.0) ** 2 / 6.0
    need_b = 2.0 + 0.5 * v_back + jnp.maximum(v_back - v_new, 0.0) ** 2 / 6.0
    accept = ((gf > need_f * fac) & (gb > need_b * fac)) | (st.nolook & (gf > -1) )
    # merge barrier (cbf): an AV merges only if the car it cuts in front of can stay behind it braking at 3 m/s^2, and it
    # can stay behind the car it merges behind
    veto_m = jnp.zeros(N, bool)
    h_b = gb - (CBF["d0"] + 0.5 * v_back + jnp.maximum(v_back - v_new, 0.0) ** 2 / (2 * 3.0))
    h_f = gf - (CBF["d0"] + 0.3 * v_new + jnp.maximum(v_new - v_ahead, 0.0) ** 2 / (2 * CBF["b"]))
    if SHIELD == "cbf":
        veto_m = st.av & want & accept & ((h_b < 0) | (h_f < 0))
        accept = accept & ~veto_m
    parity = (jnp.round(st.t / DT).astype(jnp.int32) % 2) == lane
    do_lc = want & accept & parity & (u_lc < jnp.where(must_lc, 0.4, 0.08)) & ~distracted
    ss_crash = do_lc & ((gf < 0) | (gb < 0))
    trk_new = jnp.where(do_lc, tgt, st.trk)
    lc_t = jnp.where(do_lc, 3.0, jnp.maximum(st.lc_t - DT, 0.0))
    surprise = do_lc & st.nosignal & (gb < 12) & (f_t >= 0)
    dist_t = dist_t.at[jnp.where(surprise, f_t, N)].max(1.0, mode="drop")

    # ---- passing a stopped vehicle on a single-lane two-way street, on the opposing lane when it is clear
    bike_ahead = (lead >= 0) & (st.kind[lead_c] == BIKE) & (gap_same < 15) & ~bike  # stuck behind a cyclist: overtake
    behind_t = jnp.where(on_link & (nlanes == 1) & ((blocked_ahead & (gap_same < 12) & (st.v < 0.5)) | bike_ahead),
                         st.behind_t + DT, 0.0)
    obst = lead_c
    gap_beyond = jnp.where(lead[obst] >= 0, st.s[jnp.maximum(lead[obst], 0)] - st.length[jnp.maximum(lead[obst], 0)], tlen + 50.0)
    new_s_pass = st.s[obst] + 3.0 + st.length
    do_pass = (behind_t > 4.0) & (gap_beyond > new_s_pass + 3.0) & (new_s_pass < tlen - 5.0) & (u_pass < 0.2) & ~distracted
    close_pass = do_pass & bike[obst] & ~st.av & (st.aggr | distracted) & (dice(lambda: hash_uniform(seed, st.uid, 10), jax.random.uniform(k_c, (N,))) < beh.p_close_pass)
    s_new = jnp.where(do_pass, new_s_pass, s_new)
    behind_t = jnp.where(do_pass, 0.0, behind_t)

    # ---- collisions
    # crosswalks with a bus or van stopped just before them: a pedestrian can step out from behind it (p_dart)
    screen = alive & on_link & (st.stop_t > 0) & ((st.kind == BUS) | (st.kind == VAN)) & (dist < 30.0) & (leg_in >= 0)
    screen_leg = jnp.zeros(G + 1, bool).at[jnp.where(screen, leg_in, G)].set(True, mode="drop")[:G]
    disp = s_new - st.s
    la = jnp.maximum(lead_any, 0)
    rear = alive & ~wreck & (lead_any >= 0) & (disp > 0.02) & (gap_lead + disp[la] - disp < 0) & ~do_lc & ~do_pass & ~do_lc[la] & ~do_pass[la]
    cross = on_link & alive & (s_new >= tlen) & ~finishing & (mv >= 0)
    # box conflicts: both sides inside the conflict zone (car bodies)
    s_body = s_new
    near = vb & (s_body[:, None] + 1.0 > cs) & (s_body[:, None] - st.length[:, None] - 1.0 < cs)
    near_any = jnp.zeros(2 * C, bool).at[jnp.where(near, cidx, 2 * C)].max(True, mode="drop")
    near_new = jnp.zeros(2 * C, bool).at[jnp.where(near & ~wreck[:, None], cidx, 2 * C)].max(True, mode="drop")
    na, nn = near_any.reshape(C, 2), near_new.reshape(C, 2)
    hit = (na[:, 0] & nn[:, 1]) | (nn[:, 0] & na[:, 1])
    in_hit = (near & hit[jnp.maximum(ci, 0)]).any(1)
    rlr_c = jnp.zeros(C, bool).at[jnp.where(near & st.ran_red[:, None], ci, C)].max(True, mode="drop") & hit
    ped_hit_in = cross & (leg_in >= 0) & ped_on[jnp.maximum(leg_in, 0)]
    exit_box = in_box & (s_new >= tlen)
    leg_ex = net["link_leg_out"][net["mov_out"][mbox]]
    ped_hit_out = exit_box & (leg_ex >= 0) & ped_on[jnp.maximum(leg_ex, 0)]
    mid_hit = jnp.zeros(N, bool)
    if not mid_off:
        mid_hit = on_link & alive & ~wreck & (st.v > 0.5) & ~do_pass & (m_left[link] > 0) & (st.s < mx[link]) & (s_new >= mx[link]) & \
            (jnp.abs(y_mid[link] - far_edge + 0.5 * MID["lane"]) < 0.5 * MID["lane"] - MID["side"])
    ped_hit = ((ped_hit_in | ped_hit_out) & ~wreck) | mid_hit
    crashed = (rear | (in_hit & ~wreck) | ss_crash | ped_hit | close_pass) & alive
    crashed = crashed | jnp.zeros(N, bool).at[jnp.where(close_pass, obst, N)].max(True, mode="drop")
    crashed = crashed | jnp.zeros(N, bool).at[jnp.where(rear, la, N)].max(True, mode="drop")
    crashed = crashed | jnp.zeros(N, bool).at[jnp.where(ss_crash & (gf < 0), lt_, N)].max(True, mode="drop")
    crashed = crashed | jnp.zeros(N, bool).at[jnp.where(ss_crash & (gb < 0) & (gf >= 0), ft_, N)].max(True, mode="drop")
    # crash types, per event: who was involved (a cyclist, an AV) and in what manoeuvre
    ss_other = jnp.where(gf < 0, lt_, ft_)
    lc_recent = (st.lc_t > 0) | (lc_t > 2.9)  # changed lanes within the last 3 s (or this step)
    rear_bike = rear & (bike | bike[la])
    rear_merge = rear & ~rear_bike & (lc_recent | lc_recent[la])
    ss_bike = ss_crash & (bike | bike[ss_other])
    conf_with = lambda m: jnp.zeros(C, bool).at[jnp.where(near & m[:, None], ci, C)].max(True, mode="drop")  # noqa: E731
    hit_bike = hit & conf_with(bike)
    ct = net["c_type"]
    ev = {"rear-end": rear & ~rear_bike & ~rear_merge, "angle": hit & ~hit_bike & (ct == 1), "left-turn": hit & ~hit_bike & (ct == 2),
          "sideswipe": ss_crash & ~ss_bike, "merge": (rear_merge, hit & ~hit_bike & (ct == 3)), "pedestrian": ped_hit,
          "bicycle": (rear_bike, hit_bike, ss_bike, close_pass)}
    av_in = {"veh": st.av | jnp.where(rear, st.av[la], False) | jnp.where(ss_crash, st.av[ss_other], False), "conf": conf_with(st.av)}

    def n_ev(e, av=False):
        e = e if isinstance(e, tuple) else (e,)
        return sum(((x & (av_in["conf"] if x.shape[0] == C else av_in["veh"])) if av else x).sum() for x in e)
    counts = jnp.stack([n_ev(ev[c]) for c in CRASH_NAMES]).astype(jnp.float32)
    av_counts = jnp.stack([n_ev(ev[c], True) for c in CRASH_NAMES]).astype(jnp.float32)
    rlr = rlr_c.sum() + (rear & (st.ran_red | st.ran_red[la])).sum()
    tail = dict(tail_stalled=(rear & (st.stop_t[la] > 0) & ~wreck[la]).sum(), tail_pileup=(rear & wreck[la]).sum(),
                tail_distracted=(rear & (dist_t > 0)).sum(), tail_masked_ped=(ped_hit_in & screen_leg[jnp.maximum(leg_in, 0)]).sum(),
                tail_phantom=(rear & ghost[la]).sum(), tail_blind=(crashed & blind & st.av).sum(),
                tail_cutin=(rear_merge & lc_recent[la] & ~lc_recent).sum(), tail_squeeze=(do_lc & squeeze).sum(),
                blackouts=(f_start & (f_new > 0)).sum(), ghosts=(f_start & (f_new < 0)).sum(),
                imp_ped_n=ped_hit.sum(), imp_ped_speed=jnp.where(ped_hit, st.v, 0.0).sum(), imp_rear_n=rear.sum(),
                imp_rear_closing=jnp.where(rear, jnp.maximum(st.v - st.v[la], 0.0), 0.0).sum(),
                imp_stalled_closing=jnp.where(rear & (st.stop_t[la] > 0) & ~wreck[la], jnp.maximum(st.v - st.v[la], 0.0), 0.0).sum())
    new_wreck = crashed & ~wreck
    wreck_t = jnp.where(new_wreck, jnp.where(on_link, 300.0, 120.0), jnp.maximum(st.wreck_t - DT, 0.0))
    v_new = jnp.where(crashed, 0.0, v_new)
    clear_wreck = wreck & (wreck_t <= 0)
    legs_hit = jnp.where(ped_hit_in, leg_in, jnp.where(ped_hit_out, leg_ex, G))
    ped_t = st.ped_t.at[legs_hit].set(0.0, mode="drop")

    # ---- moves between tracks
    red_run = cross & (s_state == 0) & is_signal & ~((turn == 2) & stopped) & ~sneak  # clearing a left at the change is legal
    ran_red = jnp.where(cross, red_run, st.ran_red)
    to_box = cross & ~crashed
    trk_new = jnp.where(to_box, 2 * L + mv, trk_new)
    s_new = jnp.where(to_box, s_new - tlen, s_new)
    out_l = net["mov_out"][mbox]
    to_link = exit_box & ~crashed
    dest_l = net["dest_link"][st.dest]
    nxt_new = jnp.where(out_l == dest_l, -1, nh[out_l, st.dest])
    trk_new = jnp.where(to_link, box_out, trk_new)
    s_new = jnp.where(to_link, s_new - tlen, s_new)
    nxt = jnp.where(to_link, nxt_new, st.nxt)
    stopped = jnp.where(to_box | to_link | do_lc, False, stopped)
    wait_t = jnp.where(to_box | to_link, 0.0, wait_t)
    rk = net["link_rank"][out_l]
    park_s = jnp.where(to_link, jnp.where((st.kind == BUS) & (net["link_bus"][out_l] >= 0), net["link_bus"][out_l],
                                         jnp.where((st.kind == VAN) & (rk >= 2) & (u_park2 < beh.p_park) & (net["link_len"][out_l] > 50),
                                                   (0.3 + 0.4 * u_misc) * net["link_len"][out_l], -1.0)), park_s)
    done = finishing & alive & (s_new >= tlen - 1.0) & ~crashed
    # gridlock: a car that has not moved for 4 minutes (not a planned stop, not a wreck) is removed
    stuck_t = jnp.where(alive & (v_new < 0.1) & ~halted, st.stuck_t + DT, 0.0)
    teleport = alive & (stuck_t > 240.0)
    alive = alive & ~done & ~clear_wreck & ~teleport

    # ---- pedestrians
    walk = leg_walk(net, st.t)
    leg_box = jnp.zeros(G + 1).at[jnp.where(in_box, leg_ex, G)].add(1.0, mode="drop")[:G]
    near_line = on_link & alive & (st.v > 0.5) & (dist < 5.0 + 3.0 * st.v + st.v ** 2 / 5.0)  # could not stop comfortably
    leg_app = jnp.zeros(G + 1).at[jnp.where(near_line, leg_in, G)].add(1.0, mode="drop")[:G]
    soon = on_link & alive & (mv >= 0) & (enter | (st.v > 0.5)) & (dist < 5.0 + 3.0 * st.v + st.v ** 2 / 5.0)  # crosses the out-leg
    near2 = alive & (st.v > 0.5) & (d2 < 5.0 + 3.0 * st.v + st.v ** 2 / 5.0) & (in_box | (on_link & (mv >= 0)))
    leg_app = leg_app + jnp.zeros(G + 1).at[jnp.where(near2, net["link_leg_in"][B], G)].add(1.0, mode="drop")[:G]
    leg_m2 = jnp.where(m2 >= 0, net["link_leg_out"][net["mov_out"][jnp.maximum(m2, 0)]], G)
    leg_app = leg_app + jnp.zeros(G + 1).at[jnp.where(near2 & (m2 >= 0), leg_m2, G)].add(1.0, mode="drop")[:G]
    leg_app = leg_app + jnp.zeros(G + 1).at[jnp.where(soon, leg_out, G)].add(1.0, mode="drop")[:G]
    want_ped = (st.ped_t <= 0) & (u_ped[0] < net["leg_rate"] * beh.ped_scale * DT)
    lawful = walk & (leg_box == 0) & (leg_app == 0)
    # a violating pedestrian crosses against the signal or into a short gap, but does not step in front of a close car
    close = on_link & alive & (st.v > 0.5) & (dist < 4.0 + 1.5 * st.v)
    leg_close = jnp.zeros(G + 1).at[jnp.where(close, leg_in, G)].add(1.0, mode="drop")[:G]
    leg_close = leg_close + jnp.zeros(G + 1).at[jnp.where(close & (mv >= 0), leg_out, G)].add(1.0, mode="drop")[:G]
    reckless = ~lawful & (u_ped[1] < beh.p_ped_violate) & (leg_box == 0) & (leg_close == 0)
    dart = screen_leg & (jax.random.uniform(jax.random.fold_in(st.key, 8), (G,)) < beh.p_dart) & (leg_box == 0)  # ignores cars that are close
    ped_start = want_ped & (lawful | reckless | dart)
    ped_t = jnp.where(ped_start, 8.0 + 6.0 * u_ped[2], jnp.maximum(ped_t - DT, 0.0))
    ped_age = st.ped_age if known_off(beh.aeb_confirm) else jnp.where(ped_start, 0.0, st.ped_age + DT)

    mid, mid_start = st.mid, jnp.zeros(L, bool)
    if not mid_off:  # who steps out: nobody is crossing here yet, no car stands in the way, every approaching car is far enough away
        um = jax.random.uniform(jax.random.fold_in(st.key, 15), (3, L))
        full = net["link_lanes"] * MID["lane"] / MID["walk"]
        x_try = (0.2 + 0.6 * um[1]) * net["link_len"]
        t_acc = jnp.maximum(full + beh.mid_margin + 4.0 * um[2] - 2.0, 1.0)
        d_own = x_try[link] - st.s
        v_j = st.v if known_off(beh.mid_judge) else st.v + beh.mid_judge * (beh.mid_vref - st.v)  # the speed they reckon with
        bad = on_link & alive & (d_own > -st.length - 1.0) & (d_own < 1.0 + v_j * t_acc[link])
        coming_b = alive & (in_box | enter)  # on the way into the next link
        bad_b = coming_b & (d_b + x_try[B] < 1.0 + v_j * t_acc[B])
        if not known_off(beh.mid_hide):  # parked cars hide what is farther away
            far = jnp.where(beh.mid_hide > 0, beh.mid_hide, big)
            far_own = far_b = far
            if "link_clear" in net:  # streets without parked cars
                clear = net["link_clear"][jnp.maximum(jnp.asarray(beh.clear_plan, jnp.int32) - 1, 0)] & (beh.clear_plan > 0.5)
                far_own, far_b = jnp.where(clear[link], big, far), jnp.where(clear[B], big, far)
            bad, bad_b = bad & (d_own <= far_own), bad_b & (d_b + x_try[B] <= far_b)
        blocked_l = jnp.zeros(L, bool).at[jnp.where(bad, link, L)].set(True, mode="drop").at[jnp.where(bad_b, B, L)].set(True, mode="drop")
        per_h = beh.mid_rate * net["link_len"] / 1000.0  # attempts per hour on each link
        if "link_walk" in net and not known_off(beh.walk_plan):  # more on some streets than on others
            per_h = per_h * jnp.where(beh.walk_plan > 0.5, net["link_walk"][jnp.maximum(jnp.asarray(beh.walk_plan, jnp.int32) - 1, 0)], 1.0)
        mid_start = (um[0] < per_h * DT / 3600.0) & (net["link_len"] >= MID["min_len"]) & (m_left <= 0) & ~blocked_l
        left = jnp.maximum(m_left - DT, 0.0).at[jnp.where(mid_hit, link, L)].set(0.0, mode="drop")
        mid = jnp.stack([jnp.where(mid_start, x_try, mx), jnp.where(mid_start, full, left), jnp.where(mid_start, full, m_dur)])

    # ---- arrivals: 24 attempts per step, sampled from the sources by rate
    S = u_sp.shape[1]
    p_go = net["src_rate"] * beh.demand * DT / S
    src = jnp.minimum(_ss(net["src_cdf"], u_sp[0]), L - 1)
    dst = jnp.minimum(_ss(net["dest_cdf"], u_sp[1]), net["dest_link"].shape[0] - 1)
    ln = jnp.where(net["link_lanes"][src] == 2, (u_sp[2] < 0.5).astype(jnp.int32), 0)
    strk = 2 * src + ln
    is_bus = u_sp[3] < beh.p_bus
    is_van = ~is_bus & (u_sp[3] < beh.p_bus + beh.p_van)
    is_bike = ~is_bus & ~is_van & (u_sp[16] < beh.p_bike)
    is_av = ~is_bus & ~is_van & ~is_bike & (u_sp[4] < beh.p_av)
    human = ~is_av
    length = jnp.where(is_bus, 12.0, jnp.where(is_van, 7.0, jnp.where(is_bike, 1.8, 4.2 + 0.8 * u_sp[5])))
    # from the map edge: at the link start; from parking: somewhere along the block, between two cars
    s_sp = jnp.where(net["link_edge_in"][src], 0.0, (0.2 + 0.6 * u_sp[14]) * net["link_len"][src] + length)  # front bumper
    l_sp, f_sp = at_pos(strk, s_sp)
    e_gap = jnp.where(l_sp >= 0, s_new[jnp.maximum(l_sp, 0)] - st.length[jnp.maximum(l_sp, 0)] - s_sp, big)
    b_gap = jnp.where(f_sp >= 0, s_sp - length - s_new[jnp.maximum(f_sp, 0)], big)
    e_v = jnp.where(l_sp >= 0, v_new[jnp.maximum(l_sp, 0)], 99.0)
    v_sp = jnp.where(net["link_edge_in"][src], jnp.minimum(jnp.where(is_bike, 4.0, 0.5 * link_v[src]), e_v), 0.0)
    b_v = jnp.where(f_sp >= 0, v_new[jnp.maximum(f_sp, 0)], 0.0)
    ok_sp = (u_sp[6] < p_go) & (e_gap > 4.0 + v_sp) & (b_gap > 4.0 + 1.5 * b_v + b_v ** 2 / 6.0) & \
        (s_sp < net["link_len"][src]) & (pending[strk] == 0)
    # one arrival per source track per step
    first = jnp.ones(S, bool)
    for a_ in range(1, S):
        first = first.at[a_].set(~jnp.any((strk[:a_] == strk[a_]) & ok_sp[:a_]))
    ok_sp = ok_sp & first
    slots = jnp.nonzero(~alive, size=S, fill_value=0)[0]  # the first S free slots (no full sort)
    ok_sp = ok_sp & ~alive[slots]
    blocked_sp = ((u_sp[6] < p_go) & ~ok_sp).sum()
    rk0 = net["link_rank"][src]
    vals = dict(
        alive=jnp.ones(S, bool), trk=strk, s=s_sp, v=v_sp, dest=dst,
        nxt=jnp.where(src == net["dest_link"][dst], -1, nh[src, dst]), kind=jnp.where(is_bus, BUS, jnp.where(is_van, VAN, jnp.where(is_bike, BIKE, CAR))),
        v0f=jnp.where(is_bus, 0.85, jnp.where(is_av, 1.0, (0.9 + 0.3 * u_sp[7]) * beh.v0_scale)), T=jnp.where(is_av, 1.3, jnp.where(is_bus, 1.6, jnp.where(beh.T_med > 0.0, jnp.clip(beh.T_med * jnp.exp(beh.T_sigma * jax.random.normal(jax.random.fold_in(st.key, 9), (u_sp.shape[1],))), 0.25, 3.0), jnp.where(jnp.mod(u_sp[2] * 97.0, 1.0) < beh.p_tailgate, 0.35 + 0.35 * u_sp[5], 1.0 + 0.8 * u_sp[5])))),
        amax=jnp.where(is_bus | is_van | is_bike, 1.0, jnp.where(is_av, 1.6, 1.2 + 0.8 * u_sp[2])), b=jnp.where(is_av, 2.0, 1.5 + 1.0 * u_sp[4]),
        s0=(1.5 + 1.0 * u_sp[8]) * beh.s0_scale, length=length,
        runner=human & (u_sp[9] < beh.p_red), nolook=human & (u_sp[10] < beh.p_nolook),
        nosignal=human & (u_sp[11] < beh.p_nosignal), aggr=human & (u_sp[12] < beh.p_aggressive), av=is_av,
        react=jnp.where(is_av, 0.3, 0.7 + 0.8 * u_sp[13]), dist_t=jnp.zeros(S), stop_t=jnp.zeros(S),
        park_s=jnp.where(is_bus & (net["link_bus"][src] >= 0), net["link_bus"][src],
                         jnp.where(is_van & (rk0 >= 2) & (u_sp[14] < beh.p_park), (0.3 + 0.4 * u_sp[15]) * net["link_len"][src], -1.0)),
        broken=jnp.zeros(S, bool), wreck_t=jnp.zeros(S), stopped=jnp.zeros(S, bool), wait_t=jnp.zeros(S), red_t=jnp.zeros(S),
        ydec=jnp.zeros(S, jnp.int32), ran_red=jnp.zeros(S, bool), stuck_t=jnp.zeros(S), behind_t=jnp.zeros(S), lc_t=jnp.zeros(S),
        t0=jnp.full(S, st.t), acc=jnp.zeros(S), gsc=jnp.full(S, 1.25), blind_t=jnp.zeros(S), pulse_t=jnp.zeros(S),
        uid=jnp.round(st.t / DT).astype(jnp.int32) * S + jnp.arange(S, dtype=jnp.int32))  # the attempt index: stable across worlds, blocked or not
    cur = dict(alive=alive, trk=trk_new, s=s_new, v=v_new, dest=st.dest, nxt=nxt, kind=st.kind, v0f=st.v0f, T=st.T, amax=st.amax,
               b=st.b, s0=st.s0, length=st.length, runner=st.runner, nolook=st.nolook, nosignal=st.nosignal, aggr=st.aggr, av=st.av,
               react=st.react, dist_t=dist_t, stop_t=stop_t, park_s=park_s, broken=broken, wreck_t=wreck_t, stopped=stopped & alive,
               wait_t=wait_t, red_t=red_t, ydec=ydec, ran_red=ran_red, stuck_t=stuck_t, behind_t=behind_t, lc_t=lc_t, t0=st.t0,
               acc=jnp.where(alive, acc, 0.0), gsc=gsc, blind_t=jnp.where(alive, blind_t, 0.0), pulse_t=jnp.where(alive, pulse_t, 0.0),
               uid=st.uid)
    vals["amax"] = jnp.where(human & (vals["kind"] == CAR), vals["amax"] * beh.amax_scale, vals["amax"])
    if BANK is not None:  # sim-to-real: a share `bank` of human car drivers take a row of the fitted trait table
        from_bank = human & (vals["kind"] == CAR) & (jnp.mod(u_sp[8] * 613.0, 1.0) < beh.bank)
        row = jnp.minimum((jnp.mod(u_sp[13] * 7919.0, 1.0) * BANK.shape[0]).astype(jnp.int32), BANK.shape[0] - 1)
        for f, c in (("T", 0), ("s0", 1), ("amax", 2), ("b", 3)):
            vals[f] = jnp.where(from_bank, BANK[row, c] * (beh.s0_scale if f == "s0" else beh.amax_scale if f == "amax" else 1.0), vals[f])
    hard_st = st.hard
    if not known_off(beh.react_lead):  # the clock starts with hard braking and runs for the slowest reaction (1.5 s), or as long as the braking lasts
        bt, bv, bd = st.hard
        hard = alive & ~halted & (acc < -REACT["a_on"])
        start_b = hard & (bt <= 0) & (st.v > REACT["v_min"])
        on_b = alive & (start_b | ((bt > 0) & (hard | (bt < 1.5 * beh.react_lead))))
        bv = jnp.where(start_b, st.v, bv)
        bd = jnp.where(start_b, 0.0, bd) + 0.5 * (2.0 * bv - st.v - v_new) * DT
        hard_st = jnp.where(on_b, jnp.stack([jnp.where(start_b, 0.0, bt) + DT, bv, bd]), 0.0)
        hard_st = hard_st.at[:, slots].set(jnp.where(ok_sp, 0.0, hard_st[:, slots]))
    new = {k: cur[k].at[slots].set(jnp.where(ok_sp, vals[k], cur[k][slots])) for k in cur}

    lk = jnp.where(st.alive & on_link, link, L)
    link_vs = st.link_vs.at[lk].add(st.v, mode="drop")
    link_n = st.link_n.at[lk].add(1.0, mode="drop")
    # ---- AV statistics (and the RL reward)
    av0 = st.alive & st.av & ~wreck
    hard = av0 & (acc < -4.0) & (st.acc >= -4.0) & (st.v > 3.0)
    jerk = (acc - st.acc) / DT
    crash_av = av0 & crashed
    near = av0 & to_box & (jnp.where(valid & higher, tarr_m[other_m], big).min(1) < 2.0)  # entered just ahead of a car with priority
    red_av = av0 & red_run
    vals = dict(entered=to_box.sum(), finished=done.sum(), trip_s=jnp.where(done, st.t - st.t0, 0.0).sum(), spawned=ok_sp.sum(),
                blocked=blocked_sp, teleports=teleport.sum(), **dict(zip(CRASH_NAMES, counts)), red_runs=red_run.sum(),
                lane_changes=do_lc.sum(), veh_s=st.alive.sum() * DT, veh_m=(st.v * st.alive).sum() * DT, breakdowns=brk.sum(),
                stops=arrive_park.sum(), passes=do_pass.sum(), peds=ped_start.sum(), rlr_crashes=rlr,
                av_finished=(done & st.av).sum(), av_trip_s=jnp.where(done & st.av, st.t - st.t0, 0.0).sum(), av_veh_s=av0.sum() * DT,
                av_veh_m=jnp.where(av0, disp, 0.0).sum(), av_hard=hard.sum(), av_jerk2=jnp.where(av0, jerk ** 2, 0.0).sum() * DT,
                av_crash=crash_av.sum(), av_red=red_av.sum(), av_near=near.sum(), av_shield=(av0 & (shield_cut > 0.5)).sum(),
                **dict(zip(AV_CRASH, av_counts)), av_veto_junction=(veto_j & alive).sum() * DT, av_veto_merge=(veto_m & alive).sum() * DT,
                av_h_neg=(av0 & (jnp.minimum(h_stop, h_lead) < 0) & (st.v > 1.0)).sum() * DT,  # outside the barrier's safe set
                bikes=(ok_sp & is_bike).sum(), bike_s=(st.alive & bike).sum() * DT, **tail)
    m = st.m + jnp.stack([jnp.asarray(vals[k], jnp.float32) for k in METRICS])
    new["acc"] = new["acc"].at[slots].set(jnp.where(ok_sp, 0.0, new["acc"][slots]))
    new["gsc"] = new["gsc"].at[slots].set(jnp.where(ok_sp, 1.25, new["gsc"][slots]))
    out = State(key=key, t=st.t + DT, ped_t=ped_t, ped_age=ped_age, mid=mid, hard=hard_st, link_vs=link_vs, link_n=link_n, m=m, **new)
    # each AV's barrier, for display and analysis: the value (m; >= 0 safe), the keep-clear zone ahead (stopping
    # distance + margin), and what the filter did this step
    bar = dict(bar_h=jnp.minimum(jnp.minimum(h_stop, h_lead), 99.0), bar_reach=CBF["d0"] + CBF["tau"] * st.v + st.v ** 2 / (2 * CBF["b"]),
               bar_cut=jnp.where(av0, shield_cut, 0.0), bar_veto_j=veto_j & alive, bar_veto_m=veto_m & alive)
    if rl is not None:
        thw = gap_lead_c / jnp.maximum(st.v, 1.0)
        idle = (st.v < 0.5) & (g_stop > 10.0) & (gap_lead_c > 8.0) & ~halted
        team = (st.v * st.alive).sum() / jnp.maximum(st.alive.sum(), 1)
        reward = (R.progress * disp + R.team * team - R.idle * idle - R.comfort * acc ** 2 - R.hard * jnp.maximum(-acc - 3.0, 0.0) * (st.v > 2.0)
                  - R.jerk * jerk ** 2 - R.headway * jnp.maximum(0.8 - thw, 0.0) * (st.v > 1.0)
                  - R.speed * jnp.maximum(st.v - vlim, 0.0) - R.shield * shield_cut
                  + R.crash * crash_av + R.red * red_av + R.near * near)
        bad_entry = to_box & st.av & ((tmin_hi < t_clear + CBF["margin"]) | (valid & occ).any(1))
        bad_merge = do_lc & st.av & ((h_b < 0) | (h_f < 0))
        moving = st.v > 2.0  # the barrier only charges a moving AV (moving off in a queue, it is conservative by design)
        inside = jnp.maximum(jnp.maximum(-h_stop, 0.0) * moving, jnp.maximum(-h_lead, 0.0) * moving * (st.v > v_lead + 0.5))
        reward = reward - R.barrier * jnp.maximum(a_cmd - barrier, 0.0) * moving - R.inside * inside - R.veto * (bad_entry | bad_merge)
        open_road = jnp.minimum(g_stop, gap_lead_c) > 2.0 * (CBF["d0"] + CBF["tau"] * st.v + st.v ** 2 / (2 * CBF["b"])) + 20.0
        reward = reward - R.cruise * jnp.maximum(v0 - st.v, 0.0) * open_road
        ended = av0 & (done | crashed | teleport | ~alive)
        # safety margins (the barrier values, clipped): stop target, leader, junction time-to-conflict, merge gaps
        lc_ctx = on_link & (nlanes == 2)
        margins = jnp.stack([jnp.clip(h_stop, -20, 60) / 20, jnp.clip(h_lead, -20, 60) / 20, jnp.clip(h_junc, -5, 5) / 5,
                             jnp.where(lc_ctx, jnp.clip(h_b, -20, 40), 40.0) / 20, jnp.where(lc_ctx, jnp.clip(h_f, -20, 40), 40.0) / 20], 1)
        return out, dict(obs=obs, u=u_pol, aux=aux, reward=jnp.where(av0, reward, 0.0), valid=av0, done=ended, a_rule=a_rule,
                         margins=margins, crash=crash_av, near=near, red=red_av) | bar
    if diag:
        # the other party of junction and lane-change crashes (diag only; the step itself is unchanged): for a car in a hit
        # conflict zone, a car on the other side of that conflict point (a new wreck if there is one); for a lane changer,
        # the car in the target lane it cut into. -1 when there is none.
        near_b = vb & (s_body[:, None] + 1.0 > cs) & (s_body[:, None] - st.length[:, None] - 1.0 < cs)  # as in the collisions
        sl = jnp.broadcast_to(jnp.arange(N)[:, None], near_b.shape)
        o_any = jnp.full(2 * C + 1, -1).at[jnp.where(near_b, cidx, 2 * C)].max(sl, mode="drop").at[2 * C].set(-1)
        o_new = jnp.full(2 * C + 1, -1).at[jnp.where(near_b & ~wreck[:, None], cidx, 2 * C)].max(sl, mode="drop").at[2 * C].set(-1)
        o_slot = jnp.where(o_new >= 0, o_new, o_any)
        o_side = jnp.where(vb, ci * 2 + 1 - cside, 2 * C)
        in_other = jnp.where(near_b & hit[jnp.maximum(ci, 0)], o_slot[o_side], -1).max(1)
        in_other = jnp.where(in_hit & (in_other != jnp.arange(N)), in_other, -1)
        ss_party = jnp.where(ss_crash, ss_other, -1)
        bar = bar | dict(in_other=in_other, ss_other=ss_party, j_other=in_other, lc_other=ss_party)  # j_, lc_: names used by avlab.whojunc
        return out, bar | dict(obs=obs, mv=mv, enter=enter, sig_ok=sig_ok, gap_ok=gap_ok, room_ok=room_ok, room=room, cw_busy=cw_busy, dist=dist,
                         lead=lead_any, gap_lead=gap_lead, s_state=s_state, must_lc=must_lc, crashed=crashed, rear=rear,
                         ped_hit=ped_hit, mid_hit=mid_hit, mid_start=mid_start, in_hit=in_hit, ss=ss_crash, occ=(valid & occ).any(1), arriving=(valid & arriving).any(1),
                         first_other=(valid & first_other).any(1), teleport=teleport, line_stop=line_stop, halted=halted,
                         red_run=red_run, ydec=ydec, stoppable=stoppable, distracted=distracted, aeb=aeb_on, v=st.v, tlen=tlen, late_runner=late_runner)
    return out


class Sim:
    """Runs E copies of one area in a vmapped batch, with congestion-aware rerouting every `reroute_s` seconds."""

    def __init__(self, net_np, n_slots=1024, n_envs=8, beh=Behaviour(), seed=0, reroute_s=300.0, chunk=250, policy=None, masked=False):
        """`policy(obs, key) -> (u, aux)` drives the AVs (deterministically, for evaluation and GIFs); with masked=True
        it is called as policy(obs, key, av_mask) (a planner that only works on the AV rows)."""
        from . import network as NW

        self.net_np, self.NW = net_np, NW
        self.net = to_jnp(net_np)
        self.beh, self.chunk, self.reroute_s = beh, chunk, reroute_s
        self.nh = jnp.broadcast_to(jnp.asarray(net_np["nh"]), (n_envs,) + net_np["nh"].shape)
        keys = jax.random.split(jax.random.PRNGKey(seed), n_envs)
        self.st = jax.vmap(reset, in_axes=(0, None, None))(keys, self.net, n_slots)
        net, beh_ = self.net, beh

        def stp(s, h):
            if policy is None:
                return step(s, net, beh_, h)
            return step(s, net, beh_, h, rl=(policy, s.key, masked))[0]

        @jax.jit
        def run_chunk(st, nh):
            f = jax.vmap(stp)
            return jax.lax.scan(lambda s, _: (f(s, nh), None), st, None, length=chunk)[0]

        @jax.jit
        def one(st, nh):
            return jax.vmap(stp)(st, nh)

        def stp_info(s, h):
            keys = ("bar_h", "bar_reach", "bar_cut", "bar_veto_j", "bar_veto_m")
            if policy is None:
                o, d = step(s, net, beh_, h, diag=True)
            else:
                o, d = step(s, net, beh_, h, rl=(policy, s.key, masked))
            return o, {k: d[k] for k in keys}

        self.run_chunk, self.one = run_chunk, one
        self.one_info = jax.jit(lambda st, nh: jax.vmap(stp_info)(st, nh))  # one step, plus each vehicle's barrier
        self.since = 0.0

    def reroute(self):
        """Next-hop tables from each env's measured mean link speeds (free flow where no car was seen)."""
        vs, n = np.asarray(self.st.link_vs), np.asarray(self.st.link_n)
        free = self.net_np["link_v"] * 0.85
        tabs = []
        for e in range(vs.shape[0]):
            sp = np.where(n[e] > 20, vs[e] / np.maximum(n[e], 1), free)
            tabs.append(self.NW.next_hops(self.net_np, self.NW.link_tt(self.net_np, np.maximum(sp, 0.5))))
        self.nh = jnp.asarray(np.stack(tabs))
        self.st = self.st._replace(link_vs=jnp.zeros_like(self.st.link_vs), link_n=jnp.zeros_like(self.st.link_n))

    def run(self, seconds, record=None):
        """Advance `seconds`; with record=(env, every_k) also return a list of per-step snapshots of that env."""
        frames = []
        n = int(round(seconds / DT))
        while n > 0:
            if self.reroute_s and self.since >= self.reroute_s:
                self.reroute()
                self.since = 0.0
            if record is None and n >= self.chunk:
                self.st = self.run_chunk(self.st, self.nh)
                n -= self.chunk
                self.since += self.chunk * DT
            else:
                self.st = self.one(self.st, self.nh)
                n -= 1
                self.since += DT
                if record is not None and (n % record[1] == 0):
                    frames.append(jax.tree.map(lambda a: np.asarray(a[record[0]]), self.st))
        return frames


def summary(m):
    m = np.asarray(m, float)
    if m.ndim > 1:
        m = m.sum(0)
    d = dict(zip(METRICS, m))
    crashes = sum(d[k] for k in CRASH_NAMES)
    mev = max(d["entered"], 1) / 1e6
    return {"junction_entries": int(d["entered"]), "trips_started": int(d["spawned"]), "trips_finished": int(d["finished"]),
            "mean_trip_min": d["trip_s"] / max(d["finished"], 1) / 60, "vehicle_km": d["veh_m"] / 1000,
            "mean_speed_kmh": 3.6 * d["veh_m"] / max(d["veh_s"], 1), "teleports": int(d["teleports"]),
            "blocked_arrivals": int(d["blocked"]), "crashes": int(crashes),
            "crashes_per_M_junction_entries": crashes / mev, "by_type": {k: int(d[k]) for k in CRASH_NAMES},
            "red_runs_per_1000_entries": 1000 * d["red_runs"] / max(d["entered"], 1), "lane_changes": int(d["lane_changes"]),
            "breakdowns": int(d["breakdowns"]), "bus_and_delivery_stops": int(d["stops"]), "passes_on_opposing_lane": int(d["passes"]),
            "pedestrian_crossings": int(d["peds"])}
