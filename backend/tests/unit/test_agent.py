"""The learning agent: right mazes, right updates, right true values, known effects."""

import numpy as np
import pytest

from services.agents.agent_service import AgentService, Habits, World, best_values, learn, worth
from services.agents.maze import FREE, GOAL, KINDS, PIT, PRIZE, WALL, WAYS, Maze, make_maze

CORRIDOR = Maze(1, 4, (FREE, FREE, FREE, GOAL), 0)
CLIFF = World(make_maze("cliff", 12, 0, 0), goal=0, pit=100, cost=1)
CLIFF_HABITS = Habits(discount=0.999, explore=0.1, explore_end=0.1, episodes=500)


def outcomes(world, cell, action):
    """What a move can lead to, written down a second time: (chance, place, reward)."""
    maze = world.maze
    for way, chance in (
        (action, 1 - world.slip),
        ((action + 1) % 4, world.slip / 2),
        ((action - 1) % 4, world.slip / 2),
    ):
        row = cell // maze.columns + WAYS[way][0]
        column = cell % maze.columns + WAYS[way][1]
        there = row * maze.columns + column
        inside = 0 <= row < maze.rows and 0 <= column < maze.columns
        if not inside or maze.cells[there] == WALL:
            there = cell
        gain = {GOAL: world.goal, PIT: -world.pit, PRIZE: world.goal / 4}
        yield chance, there, gain.get(maze.cells[there], 0) - world.cost


# ---- Mazes


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("size", [5, 6, 11, 20])
def test_every_maze_can_be_crossed_and_comes_from_its_seed(kind, size):
    for seed in range(8):
        maze = make_maze(kind, size, 4, seed)
        assert maze == make_maze(kind, size, 4, seed)
        assert len(maze.cells) == maze.rows * maze.columns
        assert maze.cells.count(GOAL) == 1 and maze.cells[maze.start] == FREE
        assert maze.cells.count(PRIZE) == (kind == "prizes")
        row, column = divmod(maze.cells.index(GOAL), maze.columns)
        away = (maze.rows - 1 - row) + column
        assert maze.shortest() >= away
    assert kind == "cliff" or maze != make_maze(kind, size, 4, 99)


def test_a_changed_cell_becomes_a_wall_and_back():
    maze = make_maze("rooms", 11, 0, 0)
    wall, free = maze.cells.index(WALL), maze.start + 1
    changed = make_maze("rooms", 11, 0, 0, (wall, free))
    assert changed.cells[wall] == FREE and changed.cells[free] == WALL
    differ = [k for k in range(121) if maze.cells[k] != changed.cells[k]]
    assert differ == sorted([wall, free])


# ---- The truth


def test_true_values_of_a_corridor_by_hand():
    values = best_values(World(CORRIDOR, goal=10, cost=1), 0.9)
    # From the last place: 10 - 1 = 9. One before: -1 + 0.9 * 9 = 7.1, then -1 + 0.9 * 7.1.
    assert values.max(axis=1) == pytest.approx([5.39, 7.1, 9, 0], abs=1e-12)
    assert values[0] == pytest.approx([-1 + 0.9 * 5.39, 5.39] + [-1 + 0.9 * 5.39] * 2, abs=1e-12)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("discount", [0, 0.9, 0.999])
def test_true_values_agree_with_their_own_future(kind, discount):
    world = World(make_maze(kind, 9, 3, 2), slip=0.3)
    values = best_values(world, discount)
    reached = world.maze.distances()
    for cell, kind_of in enumerate(world.maze.cells):
        if kind_of != FREE or cell not in reached:
            assert not values[cell].any()
            continue
        for action in range(4):
            hoped = sum(
                chance * (reward + discount * values[there].max())
                for chance, there, reward in outcomes(world, cell, action)
            )
            assert values[cell, action] == pytest.approx(hoped, abs=1e-9)


def test_the_best_way_is_worth_what_it_promises():
    world = World(make_maze("rooms", 11, 3, 1), slip=0.2)
    values = best_values(world, 0.97)
    assert worth(world, values, 0.97) == pytest.approx(values[world.maze.start].max(), abs=1e-9)
    # Running into a wall for ever costs 0.05 / (1 - 0.97), without a slippery floor.
    left = np.tile([0.0, 0, 0, 1], (121, 1))
    dry = World(world.maze)
    assert worth(dry, left, 0.97) == pytest.approx(-0.05 / 0.03, abs=1e-9)


def test_worth_agrees_with_many_walks():
    world = World(make_maze("cliff", 8, 0, 0), slip=0.2)
    table, rng = best_values(world, 0.95), np.random.default_rng(1)
    table[world.maze.start] = [1, 0, 0, 1]  # two equally good moves: chance decides
    brought = []
    for _ in range(4000):
        cell, total, weight = world.maze.start, 0.0, 1.0
        while world.maze.cells[cell] == FREE and weight > 1e-6:
            best = np.flatnonzero(table[cell] == table[cell].max())
            chances, places, rewards = zip(*outcomes(world, cell, rng.choice(best)), strict=True)
            k = rng.choice(3, p=chances)
            total, weight, cell = total + weight * rewards[k], weight * 0.95, places[k]
        brought.append(total)
    error = np.std(brought) / 4000**0.5
    assert abs(np.mean(brought) - worth(world, table, 0.95)) < 4 * error


# ---- Learning


@pytest.mark.parametrize("rule", ["q", "sarsa", "expected"])
def test_every_move_is_walked_and_learned_by_the_rule(rule):
    """Replays the whole training: each value has to follow from the ones before it."""
    world = World(make_maze("field", 7, 2, 3), slip=0.25)
    habits = Habits(rate=0.3, explore=0.6, explore_end=0.1, decay=0.9, guess=1, episodes=40)
    table, random = np.ones((49, 4)), []
    for episode, walk in enumerate(learn(rule, world, habits)):
        explore = max(0.1, 0.6 * 0.9**episode)
        places, actions = walk["places"], walk["actions"]
        assert places[0] == world.maze.start and len(places) == len(actions) + 1
        total = 0
        for k, (cell, action, there) in enumerate(zip(places, actions, places[1:], strict=False)):
            ways = list(outcomes(world, cell, action))
            pushed = k in walk["slips"]
            assert there in [place for _, place, _ in (ways[1:] if pushed else ways[:1])]
            reward = next(gain for _, place, gain in ways if place == there)
            total += reward
            ahead = table[there]
            if world.maze.cells[there] != FREE:
                future = 0
            elif rule == "q":
                future = ahead.max()
            elif rule == "expected":
                future = (1 - explore) * ahead.max() + explore * ahead.mean()
            elif k + 1 < len(actions):
                future = ahead[actions[k + 1]]
            else:
                future = None  # broken off: the move it had chosen is not shown
            if future is not None:
                hoped = 0.7 * table[cell, action] + 0.3 * (reward + 0.97 * future)
                assert walk["values"][k] == pytest.approx(hoped, abs=1e-12)
            random.append(table[cell, action] < table[cell].max())
            table[cell, action] = walk["values"][k]
        assert walk["reward"] == pytest.approx(total, abs=1e-9)
        assert walk["end"] == world.maze.cells[places[-1]]
        assert np.array_equal(table, walk["table"])
    assert 0 < np.mean(random) < 0.6


def test_random_moves_are_as_frequent_as_said():
    world = World(Maze(5, 5, (FREE,) * 24 + (GOAL,), 0))
    habits = Habits(explore=0.4, decay=1, episodes=400, rate=0.001, guess=0, limit=50)
    table, off, count = np.zeros((25, 4)), 0, 0
    for walk in learn("q", world, habits):
        for cell, action, value in zip(
            walk["places"], walk["actions"], walk["values"], strict=False
        ):
            if (table[cell] == table[cell].max()).sum() == 1:
                off += table[cell, action] < table[cell].max()
                count += 1
            table[cell, action] = value
    # A random move is the best one by chance in one of four.
    assert off / count == pytest.approx(0.3, abs=4 * (0.3 * 0.7 / count) ** 0.5)


def test_the_answer_can_be_replayed_and_measured():
    world = World(make_maze("rooms", 11, 3, 0), slip=0.1)
    habits = Habits(episodes=250)
    result = AgentService().train(world, habits, ("q", "expected"))
    truth, inside = np.array(result["truth"]), result["maze"]["reachable"]
    assert truth == pytest.approx(best_values(world, 0.97))
    for agent in result["agents"]:
        history, frames = agent["history"], agent["frames"]
        assert len(history["reward"]) == 250 and len(history["error"]) == 251
        assert frames[0]["episode"] == 1 and frames[-1]["episode"] == 250 and len(frames) <= 80
        walks = list(learn(agent["rule"], world, habits))
        table = None
        for frame in frames:
            k = frame["episode"]
            table = np.array(frame["table"])
            off = np.abs(table[inside].max(axis=1) - truth[inside].max(axis=1))
            assert history["error"][k - 1] == pytest.approx(np.sqrt((off**2).mean()), rel=1e-12)
            for cell, action, value in zip(
                frame["places"], frame["actions"], frame["values"], strict=False
            ):
                table[cell, action] = value
            off = np.abs(table[inside].max(axis=1) - truth[inside].max(axis=1))
            assert history["largest_error"][k] == pytest.approx(off.max(), rel=1e-12)
            assert frame["places"] == walks[k - 1]["places"]
            assert frame["worth"] <= result["best"] + 1e-9
        assert np.array_equal(table, walks[-1]["table"])


def test_q_learning_finds_every_true_value():
    world = World(make_maze("rooms", 5, 1, 0))
    habits = Habits(explore=1, explore_end=1, episodes=1000, rate=1)
    result = AgentService().train(world, habits, ("q",))
    assert result["agents"][0]["history"]["error"][-1] < 1e-9


def test_sarsa_keeps_away_from_the_cliff():
    result = AgentService().train(CLIFF, CLIFF_HABITS, ("q", "sarsa"))
    quick, careful = result["agents"]
    assert result["maze"]["shortest"] == 13
    assert quick["frames"][-1]["worth"] == pytest.approx(result["best"], abs=1e-9)
    assert careful["frames"][-1]["worth"] < result["best"] - 1
    late = [np.mean(agent["history"]["reward"][-300:]) for agent in (quick, careful)]
    assert late[1] > late[0]


def test_without_exploration_the_small_prize_is_enough():
    world = World(make_maze("prizes", 11, 0, 1), cost=0)
    habits = {"explore": 0, "explore_end": 0}
    service = AgentService()
    stuck = service.train(world, Habits(**habits), ("q",))["agents"][0]
    assert set(stuck["history"]["end"][-100:]) == {PRIZE} and GOAL not in stuck["history"]["end"]
    hopeful = service.train(world, Habits(guess=10, **habits), ("q",))
    history = hopeful["agents"][0]["history"]
    assert history["end"][-1] == GOAL
    assert hopeful["agents"][0]["frames"][-1]["worth"] == pytest.approx(hopeful["best"])


# ---- Over HTTP


def test_over_http(client, post):
    choices = client.get("/maze_choices").get_json()
    assert [kind["name"] for kind in choices["kind"]] == list(KINDS)
    body = {"kind": "maze", "size": 9, "episodes": 30, "rules": ["sarsa"], "slip": 0.2}
    result = post("/train_agent", **body)
    assert result == post("/train_agent", **body)
    assert result != post("/train_agent", **body, seed=1)
    assert [agent["rule"] for agent in result["agents"]] == ["sarsa"]
    walled = post("/train_agent", kind="cliff", size=5, changed=[13, 14], episodes=3)
    assert walled["maze"]["shortest"] is None


@pytest.mark.parametrize(
    "wrong",
    [
        {"kind": "castle"},
        {"size": 4},
        {"size": 21},
        {"rules": []},
        {"rules": ["dqn"]},
        {"rules": [["q"]]},
        {"rules": "q"},
        {"discount": 1},
        {"rate": 0},
        {"slip": 1.1},
        {"goal": "much"},
        {"changed": [-1]},
        {"changed": [True]},
        {"changed": [5000]},
        {"changed": [110]},  # the start
        {"changed": [10]},  # the goal
        {"episodes": 2000, "limit": 2000},
    ],
)
def test_wrong_input_is_explained(client, wrong):
    answer = client.post("/train_agent", json=wrong)
    assert answer.status_code == 400 and answer.get_json()["error"]
