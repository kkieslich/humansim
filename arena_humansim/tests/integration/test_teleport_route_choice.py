"""zone_route_choice in the node: walkers take a stair over a long walkable detour, wheelchairs walk, same seed same run."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.core.teleport_zones import CHOICE_INTERVAL, STRIKE_MOVE_M
from arena_humansim.utils.scenario import AgentConfig, ModuleConfig, ScenarioConfig, SimulationParams, WallConfig
from arena_humansim.utils.types import Pose2D
from arena_humansim_msgs.msg import TeleportZone
from arena_humansim_msgs.srv import SetTeleportZones
from geometry_msgs.msg import Point32
from geometry_msgs.msg import Pose2D as Pose2DMsg
from rclpy.parameter import Parameter

# rooms A (x 0-10) and B (x 20-30) joined by a 3 m corridor over the top and by a stair whose halves are pockets off the facing walls
SEGMENTS = [
    ((0.0, 0.0), (10.0, 0.0)),
    ((0.0, 0.0), (0.0, 10.0)),
    ((0.0, 10.0), (3.0, 10.0)),
    ((6.0, 10.0), (10.0, 10.0)),
    ((10.0, 0.0), (10.0, 4.0)),
    ((10.0, 6.0), (10.0, 10.0)),
    ((20.0, 0.0), (30.0, 0.0)),
    ((30.0, 0.0), (30.0, 10.0)),
    ((20.0, 10.0), (23.0, 10.0)),
    ((26.0, 10.0), (30.0, 10.0)),
    ((20.0, 0.0), (20.0, 4.0)),
    ((20.0, 6.0), (20.0, 10.0)),
    ((3.0, 10.0), (3.0, 22.0)),
    ((6.0, 10.0), (6.0, 19.0)),
    ((3.0, 22.0), (26.0, 22.0)),
    ((6.0, 19.0), (23.0, 19.0)),
    ((26.0, 22.0), (26.0, 10.0)),
    ((23.0, 19.0), (23.0, 10.0)),
    ((10.0, 4.0), (14.0, 4.0)),
    ((10.0, 6.0), (14.0, 6.0)),
    ((14.0, 4.0), (14.0, 6.0)),
    ((16.0, 4.0), (20.0, 4.0)),
    ((16.0, 6.0), (20.0, 6.0)),
    ((16.0, 4.0), (16.0, 6.0)),
]
# the same rooms and stair pockets without the corridor: only the stair joins them
NO_CORRIDOR = [
    ((0.0, 0.0), (10.0, 0.0)),
    ((0.0, 0.0), (0.0, 10.0)),
    ((0.0, 10.0), (10.0, 10.0)),
    ((10.0, 0.0), (10.0, 4.0)),
    ((10.0, 6.0), (10.0, 10.0)),
    ((20.0, 0.0), (30.0, 0.0)),
    ((30.0, 0.0), (30.0, 10.0)),
    ((20.0, 10.0), (30.0, 10.0)),
    ((20.0, 0.0), (20.0, 4.0)),
    ((20.0, 6.0), (20.0, 10.0)),
    *SEGMENTS[18:],
]
GOAL = Pose2D(x=25.0, y=5.0)


def _half(name: str, destination: str, entry: tuple[float, float, float], hold: tuple[float, float], box: tuple[float, float, float, float]) -> TeleportZone:
    z = TeleportZone()
    z.name, z.destinations, z.kind, z.open, z.delay = name, [destination], "stairs", True, 0.0
    z.entry = Pose2DMsg(x=entry[0], y=entry[1], theta=entry[2])
    z.wait = Pose2DMsg(x=entry[0] - 0.8 * math.cos(entry[2]), y=entry[1] - 0.8 * math.sin(entry[2]), theta=entry[2])
    z.hold = Pose2DMsg(x=hold[0], y=hold[1], theta=entry[2])
    x0, y0, x1, y1 = box
    z.footprint = [Point32(x=x, y=y, z=0.0) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return z


def _manager(manager_factory: Callable[..., AgentManager], name: str, choice: bool, agents: list[AgentConfig], segments: list | None = None) -> AgentManager:
    walls = [WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(SEGMENTS if segments is None else segments)]
    scenario = ScenarioConfig(name=name, simulation=SimulationParams(seed=5, dt=0.05), modules=ModuleConfig(global_planner="navmesh"), walls=walls, agents=agents)
    mgr = manager_factory(scenario, node_name=f"test_{name}", extra_params=[Parameter("zone_route_choice", Parameter.Type.BOOL, choice)])
    zones = [_half("st_a", "st_b", (10.0, 5.0, 0.0), (13.55, 5.0), (10.0, 4.0, 14.0, 6.0)), _half("st_b", "st_a", (20.0, 5.0, math.pi), (16.45, 5.0), (16.0, 4.0, 20.0, 6.0))]
    assert mgr._set_teleport_zones_callback(SetTeleportZones.Request(zones=zones), SetTeleportZones.Response()).success
    return mgr


def _pos(mgr: AgentManager, aid: int) -> tuple[float, float]:
    i = mgr._pool.idx(aid)
    return float(mgr._pool.pos[i, 0]), float(mgr._pool.pos[i, 1])


def _pair() -> list[AgentConfig]:
    return [
        AgentConfig(agent_id=1, spawn_pose=Pose2D(x=5.0, y=5.0), goal_sequence=[GOAL], desired_velocity=1.2),
        AgentConfig(agent_id=2, agent_type="wheelchair_manual", spawn_pose=Pose2D(x=5.0, y=2.5), goal_sequence=[GOAL], desired_velocity=0.9),
    ]


def test_walker_takes_the_stair_and_a_wheelchair_walks_the_detour(manager_factory: Callable[..., AgentManager]) -> None:
    mgr = _manager(manager_factory, "route_choice_on", True, _pair())
    took_stair = wheelchair_round = False
    adult_at, chair_at = None, None
    for n in range(2400):
        mgr.tick()
        if 1 in mgr._zones.transfers:
            took_stair |= mgr._zones.transfers[1].zone == "st_a"
        assert 2 not in mgr._zones.transfers
        if 2 in mgr._agents:
            wheelchair_round |= _pos(mgr, 2)[1] > 15.0
        if adult_at is None and 1 in mgr._agents and math.dist(_pos(mgr, 1), (GOAL.x, GOAL.y)) < 1.0:
            adult_at = n
        if chair_at is None and 2 in mgr._agents and math.dist(_pos(mgr, 2), (GOAL.x, GOAL.y)) < 1.0:
            chair_at = n
        if adult_at is not None and chair_at is not None:
            break
    assert took_stair and wheelchair_round
    assert adult_at is not None and chair_at is not None
    assert adult_at < chair_at


def test_without_route_choice_the_walker_walks_the_detour(manager_factory: Callable[..., AgentManager]) -> None:
    mgr = _manager(manager_factory, "route_choice_off", False, _pair()[:1])
    went_round = False
    for _ in range(1200):
        mgr.tick()
        assert 1 not in mgr._zones.transfers
        went_round |= _pos(mgr, 1)[1] > 15.0
        if went_round:
            break
    assert went_round


def test_same_seed_same_run_with_route_choice(manager_factory: Callable[..., AgentManager]) -> None:
    def crowd() -> list[AgentConfig]:
        out = []
        for k in range(8):
            out.append(AgentConfig(agent_id=k + 1, agent_type="wheelchair_manual" if k % 4 == 3 else "adult", spawn_pose=Pose2D(x=2.0 + 1.0 * k, y=1.5 + 0.9 * (k % 3)), goal_sequence=[GOAL], desired_velocity=1.0 + 0.05 * k))
            out.append(AgentConfig(agent_id=k + 21, spawn_pose=Pose2D(x=22.0 + 0.9 * k, y=2.0 + 0.8 * (k % 4)), goal_sequence=[Pose2D(x=5.0, y=5.0)], desired_velocity=1.1))
        return out

    runs = []
    for r in range(2):
        mgr = _manager(manager_factory, f"route_choice_seed_{r}", True, crowd())
        trace = []
        for n in range(700):
            mgr.tick()
            if n % 50 == 49:
                ids = sorted(mgr._agents)
                trace.append((tuple(ids), np.array([_pos(mgr, a) for a in ids]), tuple(sorted((a, t.zone) for a, t in mgr._zones.transfers.items()))))
        runs.append(trace)
    used = {zone for _, _, ts in runs[0] for _, zone in ts}
    assert used  # some walkers took the stair
    for (ids_a, pos_a, tr_a), (ids_b, pos_b, tr_b) in zip(runs[0], runs[1], strict=True):
        assert ids_a == ids_b
        assert np.array_equal(pos_a, pos_b)
        assert tr_a == tr_b


def test_a_stair_half_whose_hold_lies_on_the_seam_wall_is_refused(manager_factory: Callable[..., AgentManager]) -> None:
    mgr = _manager(manager_factory, "route_choice_refuse", True, [])
    bad = _half("st_a", "st_b", (10.0, 5.0, 0.0), (14.0, 5.0), (10.0, 4.0, 14.0, 6.0))
    good = _half("st_b", "st_a", (20.0, 5.0, math.pi), (16.45, 5.0), (16.0, 4.0, 20.0, 6.0))
    response = mgr._set_teleport_zones_callback(SetTeleportZones.Request(zones=[bad, good]), SetTeleportZones.Response())
    assert not response.success
    assert "st_a" in response.message and "st_b" not in response.message.split("[")[1].split("]")[0]
    assert set(mgr._zones.zones) == {"st_a", "st_b"}  # the zones set before stay


def test_a_stair_flight_takes_its_delay_between_the_seam_and_the_landing(manager_factory: Callable[..., AgentManager]) -> None:
    mgr = _manager(manager_factory, "route_choice_flight", True, _pair()[:1])
    zones = [_half("st_a", "st_b", (10.0, 5.0, 0.0), (13.55, 5.0), (10.0, 4.0, 14.0, 6.0)), _half("st_b", "st_a", (20.0, 5.0, math.pi), (16.45, 5.0), (16.0, 4.0, 20.0, 6.0))]
    zones[0].delay = 3.0
    assert mgr._set_teleport_zones_callback(SetTeleportZones.Request(zones=zones), SetTeleportZones.Response()).success
    boarded = landed = None
    between = []
    for n in range(1200):
        mgr.tick()
        if 1 in mgr._zones.flying and boarded is None:
            boarded = n
        x, y = _pos(mgr, 1)
        if boarded is not None and landed is None and 14.0 < x < 16.0:
            between.append(x)
        if boarded is not None and landed is None and 1 not in mgr._zones.flying:
            landed = n
            assert 16.0 <= x <= 20.0
            break
    assert boarded is not None and landed is not None
    assert (landed - boarded) * 0.05 >= 3.0 - 1e-9
    assert len(between) > 10 and between == sorted(between)


def test_a_queue_of_walkers_through_a_stair_with_a_flight_all_land_soon_after_the_delay(manager_factory: Callable[..., AgentManager]) -> None:
    import attrs

    from .test_teleport_zones import PLANNERS, STAIRS_WALLS, _scenario, _set_zones, _stair_half

    zones = [_stair_half("st_a", "st_b", "stairs", 0.0, b_side=False), _stair_half("st_b", "st_a", "stairs", 0.0, b_side=True)]
    zones[0].delay = 4.0
    scenario = attrs.evolve(_scenario("flight_queue", "navmesh", riders=16), walls=_scenario("x", "navmesh").walls + STAIRS_WALLS)
    mgr = manager_factory(scenario, node_name="test_flight_queue", extra_params=PLANNERS["navmesh"])
    assert _set_zones(mgr, zones).success
    since: dict[int, int] = {}
    longest: dict[int, int] = {}
    flew: set[int] = set()
    for n in range(20 * 120):
        mgr.tick()
        for aid in mgr._zones.flying:
            flew.add(aid)
            since.setdefault(aid, n)
            longest[aid] = n - since[aid]
        for aid in [a for a in since if a not in mgr._zones.flying]:
            del since[aid]
        if len(flew) >= 10 and not mgr._zones.flying and not mgr._agents:
            break
    assert len(flew) >= 10
    assert not mgr._zones.flying
    assert max(longest.values()) * 0.05 <= 4.0 + 3.0


def test_a_hard_reset_mid_flight_leaves_no_flight_for_the_next_crowd(manager_factory: Callable[..., AgentManager]) -> None:
    from arena_humansim_msgs.srv import ResetSimulation

    mgr = _manager(manager_factory, "flight_reset", True, _pair()[:1])
    zones = [_half("st_a", "st_b", (10.0, 5.0, 0.0), (13.55, 5.0), (10.0, 4.0, 14.0, 6.0)), _half("st_b", "st_a", (20.0, 5.0, math.pi), (16.45, 5.0), (16.0, 4.0, 20.0, 6.0))]
    zones[0].delay = 3.0
    assert mgr._set_teleport_zones_callback(SetTeleportZones.Request(zones=zones), SetTeleportZones.Response()).success
    for _ in range(1200):
        mgr.tick()
        if 1 in mgr._zones.flying:
            break
    assert 1 in mgr._zones.flying
    assert mgr._reset_callback(ResetSimulation.Request(soft=False), ResetSimulation.Response()).success
    assert not mgr._zones.flying and not mgr._zones._climbs


def test_a_wheelchair_pushed_onto_a_running_escalator_half_walks_off_it(manager_factory: Callable[..., AgentManager]) -> None:
    agents = [AgentConfig(agent_id=1, agent_type="wheelchair_manual", spawn_pose=Pose2D(x=11.0, y=5.0, theta=math.pi), goal_sequence=[Pose2D(x=5.0, y=5.0)], desired_velocity=0.9)]
    mgr = _manager(manager_factory, "chair_belt", False, agents)
    zones = [_half("st_a", "st_b", (10.0, 5.0, 0.0), (13.55, 5.0), (10.0, 4.0, 14.0, 6.0)), _half("st_b", "", (20.0, 5.0, math.pi), (16.45, 5.0), (16.0, 4.0, 20.0, 6.0))]
    for z, belt in zip(zones, (0.6, -0.6), strict=True):
        z.kind, z.belt = "escalator", belt
    zones[1].destinations = []
    assert mgr._set_teleport_zones_callback(SetTeleportZones.Request(zones=zones), SetTeleportZones.Response()).success
    for _ in range(20 * 30):
        mgr.tick()
    assert _pos(mgr, 1)[0] < 10.0
    assert 1 not in mgr._zones.riders


def test_a_walker_pushed_back_past_the_seam_it_landed_on_walks_on_instead_of_flying_back(manager_factory: Callable[..., AgentManager]) -> None:
    mgr = _manager(manager_factory, "landed_push", True, _pair()[:1])
    zones = [_half("st_a", "st_b", (10.0, 5.0, 0.0), (13.55, 5.0), (10.0, 4.0, 14.0, 6.0)), _half("st_b", "st_a", (20.0, 5.0, math.pi), (16.45, 5.0), (16.0, 4.0, 20.0, 6.0))]
    zones[0].delay = zones[1].delay = 2.0
    assert mgr._set_teleport_zones_callback(SetTeleportZones.Request(zones=zones), SetTeleportZones.Response()).success
    flew = 0
    pushed = False
    for _ in range(20 * 60):
        was = 1 in mgr._zones.flying
        mgr.tick()
        if 1 not in mgr._agents:
            break
        if 1 in mgr._zones.flying and not was:
            flew += 1
        if was and 1 not in mgr._zones.flying and not pushed:
            i = mgr._pool.idx(1)
            mgr._pool.pos[i, 0] = 16.35  # pushed back past st_b's hold line (16.45)
            pushed = True
    assert pushed and flew == 1
    assert 1 not in mgr._agents or _pos(mgr, 1)[0] > 20.0


def test_crowds_crossing_a_two_way_stair_without_a_flight_both_ways_get_through(manager_factory: Callable[..., AgentManager]) -> None:
    # 12 walkers each way at once: each queue's front walker stands on the other's landing
    agents = []
    for k in range(12):
        agents.append(AgentConfig(agent_id=k + 1, spawn_pose=Pose2D(x=1.5 + 0.9 * (k % 8), y=1.5 + 1.1 * (k // 8)), goal_sequence=[Pose2D(x=25.0, y=5.0)], desired_velocity=1.0 + 0.03 * k))
        agents.append(AgentConfig(agent_id=k + 101, spawn_pose=Pose2D(x=21.5 + 0.9 * (k % 8), y=1.5 + 1.1 * (k // 8)), goal_sequence=[Pose2D(x=5.0, y=5.0)], desired_velocity=1.1))
    scenario = ScenarioConfig(name="two_way_stair", simulation=SimulationParams(seed=5, dt=0.05), modules=ModuleConfig(global_planner="navmesh"), walls=[WallConfig(name=f"w{i}", start=Pose2D(x=a[0], y=a[1]), end=Pose2D(x=b[0], y=b[1])) for i, (a, b) in enumerate(NO_CORRIDOR)], agents=agents)
    mgr = manager_factory(scenario, node_name="test_two_way_stair")
    zones = [_half("st_a", "st_b", (10.0, 5.0, 0.0), (13.55, 5.0), (10.0, 4.0, 14.0, 6.0)), _half("st_b", "st_a", (20.0, 5.0, math.pi), (16.45, 5.0), (16.0, 4.0, 20.0, 6.0))]
    assert mgr._set_teleport_zones_callback(SetTeleportZones.Request(zones=zones), SetTeleportZones.Response()).success
    over = set()
    for _ in range(20 * 100):
        mgr.tick()
        for aid in list(mgr._agents):
            x = _pos(mgr, aid)[0]
            if (aid < 100 and x > 20.0) or (aid > 100 and x < 10.0):
                over.add(aid)
    assert len([a for a in over if a < 100]) >= 10 and len([a for a in over if a > 100]) >= 10


def test_a_walker_that_cannot_walk_to_the_stair_half_it_chose_chooses_again(manager_factory: Callable[..., AgentManager]) -> None:
    """The stair choice prices legs without checking their funnels against the walls; where the walker's own route to
    the half it chose then fails, that half is struck off for it, the leg is on record and it takes the corridor."""
    mgr = _manager(manager_factory, "unroutable_leg", True, _pair()[:1])
    planner = mgr._global_planner
    point = mgr._zones._inner(mgr._zones.zones["st_a"])
    plan_group = planner._plan_group_steps

    def no_walked_route_to_the_half(router, group, base=None):  # noqa: ANN001, ANN202 - wraps NavMeshPlanner._plan_group_steps
        plans = yield from plan_group(router, group, base)
        if not planner._pricing:
            for aid, _, target in group:
                if math.dist((target.x, target.y), (point.x, point.y)) < 1e-2:
                    plans.pop(aid, None)
        return plans

    planner._plan_group_steps = no_walked_route_to_the_half
    noted: list[tuple] = []
    note = planner._note_unroutable

    def record(agent_id, pos, target, reachable):  # noqa: ANN001, ANN202 - wraps GlobalPlanner._note_unroutable
        noted.append((agent_id, round(target.x, 3), round(target.y, 3)))
        note(agent_id, pos, target, reachable)

    planner._note_unroutable = record
    went_round = struck = False
    for _ in range(1600):
        mgr.tick()
        struck |= "st_a" in mgr._zones._unwalkable.get(1, ((), {}))[1]
        went_round |= _pos(mgr, 1)[1] > 15.0
        if went_round:
            break
    assert (1, round(point.x, 3), round(point.y, 3)) in noted
    assert struck
    assert went_round


def _fail_legs_to(mgr: AgentManager, half: str, where: Callable[[float, float], bool]) -> None:
    """Make the walked (verified) route to `half` fail from where `where` holds; the priced one stays."""
    planner = mgr._global_planner
    point = mgr._zones._inner(mgr._zones.zones[half])
    plan_group = planner._plan_group_steps

    def failing(router, group, base=None):  # noqa: ANN001, ANN202 - wraps NavMeshPlanner._plan_group_steps
        plans = yield from plan_group(router, group, base)
        if not planner._pricing:
            for aid, pos, target in group:
                if math.dist((target.x, target.y), (point.x, point.y)) < 1e-2 and where(pos.x, pos.y):
                    plans.pop(aid, None)
        return plans

    planner._plan_group_steps = failing


def test_a_struck_stair_half_comes_back_once_the_walker_moved_away(manager_factory: Callable[..., AgentManager]) -> None:
    """Whether a leg can be walked depends on where the walker comes from: a half struck off where the leg failed comes
    back once the walker has moved `STRIKE_MOVE_M` from there, before `CHOICE_INTERVAL` passed."""
    mgr = _manager(manager_factory, "strike_moves", True, _pair()[:1])
    _fail_legs_to(mgr, "st_a", lambda x, y: y < 6.0)
    struck_at = None
    back = False
    for n in range(1200):
        mgr.tick()
        entry = mgr._zones._unwalkable.get(1)
        if struck_at is None and entry is not None and "st_a" in entry[1]:
            struck_at = (n, entry[1]["st_a"][:2])
        if struck_at is not None and math.dist(_pos(mgr, 1), struck_at[1]) > STRIKE_MOVE_M + 0.3:
            back = entry is None or "st_a" not in entry[1]
            assert (n - struck_at[0]) * 0.05 < CHOICE_INTERVAL
            break
    assert struck_at is not None
    assert back


def test_a_walker_with_every_option_struck_and_no_walk_gets_one_warning(manager_factory: Callable[..., AgentManager]) -> None:
    """Rooms joined by the stair alone, whose half the walker cannot walk to: it stands, the planner warns once that it
    stands, and the half is tried again only once it moved `STRIKE_MOVE_M` or `CHOICE_INTERVAL` passed (not every tick)."""
    mgr = _manager(manager_factory, "strike_all", True, _pair()[:1], segments=NO_CORRIDOR)
    _fail_legs_to(mgr, "st_a", lambda x, y: True)
    planner = mgr._global_planner
    strikes = []
    last = None
    seconds = 4 * CHOICE_INTERVAL
    for n in range(int(seconds / 0.05)):
        mgr.tick()
        entry = mgr._zones._unwalkable.get(1)
        since = None if entry is None or "st_a" not in entry[1] else entry[1]["st_a"][2]
        if since is not None and since != last:
            strikes.append(since)
            last = since
    assert strikes
    assert len(strikes) <= seconds / CHOICE_INTERVAL + 2
    assert len(planner.stood) == 1 and planner.stood[0][0] == 1


def test_without_route_choice_a_struck_half_still_comes_back_by_time(manager_factory: Callable[..., AgentManager]) -> None:
    """Without route choice the stair is the only way between the rooms; a walker that cannot walk to its half stands,
    and the half comes back every `CHOICE_INTERVAL` (sim time), not only once it moves."""
    mgr = _manager(manager_factory, "strike_no_choice", False, _pair()[:1], segments=NO_CORRIDOR)
    _fail_legs_to(mgr, "st_a", lambda x, y: True)
    strikes: list[tuple[float, float, float]] = []
    carried = None
    for k in range(int(4 * CHOICE_INTERVAL / 0.05)):
        mgr.tick()
        entry = mgr._zones._unwalkable.get(1)
        if entry is not None and "st_a" in entry[1] and (not strikes or entry[1]["st_a"][2] != strikes[-1][2]):
            strikes.append(entry[1]["st_a"])
        idx = mgr._pool._id_to_idx.get(1)
        if carried is None and idx is not None and mgr._pool.pos[idx, 0] > 16.0:
            carried = (k + 1) * 0.05
            break
    # once the walker stands, its half is struck again where it stands, a CHOICE_INTERVAL after the last strike; a walker
    # that stands past the half's seam when the half comes back is carried over instead, also not before that
    by_time = [(a, b) for a, b in zip(strikes, strikes[1:], strict=False) if math.dist(a[:2], b[:2]) <= STRIKE_MOVE_M]
    assert by_time or carried is not None
    assert all(b[2] - a[2] >= CHOICE_INTERVAL - 1e-6 for a, b in by_time)
    if carried is not None:
        assert carried - strikes[-1][2] >= CHOICE_INTERVAL - 0.1
