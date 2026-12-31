"""An agent in a small world, and eight ways to find out what to do in it."""

import numpy as np

from labs.lab import Dial, Example, Frame, Lab, Method, cells, dots, lines, number, shown, words
from labs.slopes import Adam, Layers, Value

# . free, # wall, G goal, X pit, S start
MAP = ["...#.G", ".#...X", "......", "S..X.."]
ROWS, COLUMNS = len(MAP), len(MAP[0])
CELLS = ROWS * COLUMNS
MOVES = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])  # up, right, down, left
FLAT = "".join(MAP)
START, GOAL = FLAT.index("S"), FLAT.index("G")
ENDS = np.array([c in "GX" for c in FLAT])
WALLS = np.array([c == "#" for c in FLAT])
LATER = 0.95  # what a reward is worth one step later
PIT = 0.5
LONGEST = 60  # steps of an episode
BOX = (0, 0, COLUMNS, ROWS)


def _target(place, move):
    row, column = np.array(divmod(place, COLUMNS)) + MOVES[move]
    if not (0 <= row < ROWS and 0 <= column < COLUMNS) or MAP[row][column] == "#":
        return place
    return row * COLUMNS + column


TARGET = np.array([[_target(place, move) for move in range(4)] for place in range(CELLS)])


class World:
    def __init__(self, s):
        self.slip, self.cost = s.slip, s.cost
        # chances[place, move, next place]
        self.chances = np.zeros((CELLS, 4, CELLS))
        for place in range(CELLS):
            for move in range(4):
                for way in range(4):
                    share = (1 - self.slip) * (way == move) + self.slip / 4
                    self.chances[place, move, TARGET[place, way]] += share
        self.gain = np.array([{"G": 1.0, "X": -PIT}.get(c, 0.0) for c in FLAT]) - s.cost
        self.reward = self.chances @ self.gain
        self.going = 1.0 - ENDS

    def step(self, place, move, rng):
        if rng.random() < self.slip:
            move = rng.integers(4)
        new = TARGET[place, move]
        return new, self.gain[new], bool(ENDS[new])

    def worth(self, policy):
        """The exact worth of every place when the agent follows its policy for ever."""
        moves = np.einsum("pm,pmn->pn", policy, self.chances) * self.going
        reward = (policy * self.reward).sum(axis=1)
        values = np.linalg.solve(np.eye(CELLS) - LATER * moves, reward)
        return values * self.going

    def best(self):
        """The best that can be reached (value iteration)."""
        v = np.zeros(CELLS)
        for _ in range(2000):
            q = self.reward + LATER * self.chances @ v
            new = q.max(axis=1) * self.going
            if np.abs(new - v).max() < 1e-12:
                break
            v = new
        return v, q


def greedy(q):
    """Always the best move. Equal ones share the chance."""
    top = q >= q.max(axis=1, keepdims=True) - 1e-12
    return top / top.sum(axis=1, keepdims=True)


def middle(places):
    row, column = np.divmod(places, COLUMNS)
    return np.column_stack([column + 0.5, ROWS - row - 0.5])


def _ground(values, policy=None, path=()):
    heat = np.where(WALLS | ENDS, 0, values).reshape(ROWS, COLUMNS)
    names = {"G": "goal +1", "X": f"pit −{PIT}", "S": "start"}
    marks = [(i, names[c]) for i, c in enumerate(FLAT) if c in names]
    at = middle(np.array([i for i, _ in marks])) - [0, 0.36]
    layers = [
        cells(np.clip(heat, -1, 1), BOX, alpha=0.8),
        cells(np.where(WALLS, 0.12, 0).reshape(ROWS, COLUMNS), BOX, tint="soft"),
    ]
    grid = [[[0, r], [COLUMNS, r]] for r in range(ROWS + 1)] + [
        [[c, 0], [c, ROWS]] for c in range(COLUMNS + 1)
    ]
    layers.append(lines(grid, "soft", alpha=0.25, width=1))
    if policy is not None:
        arrows, sure = [], []
        for place in np.flatnonzero(~(WALLS | ENDS)):
            centre = middle(np.array([place]))[0]
            for move, chance in enumerate(policy[place]):
                if chance > 0.05:
                    way = np.array([MOVES[move][1], -MOVES[move][0]]) * 0.34
                    side = np.array([way[1], -way[0]]) * 0.25
                    tip = centre + way
                    arrows.append(
                        np.array([centre, tip, tip - way * 0.3 + side, tip, tip - way * 0.3 - side])
                    )
                    sure.append(float(chance))
        layers.append(lines(arrows, "ink", alpha=sure, width=1.8))
    if len(path) > 1:
        layers.append(lines([middle(np.array(path))], 4, alpha=0.8, width=2.5))
        layers.append(dots(middle(np.array(path[-1:])), 4, size=1.6))
    layers.append(words(at, [text for _, text in marks], size=12))
    return layers


def _teach(s, learner):
    """Runs a learner. After every episode it yields its policy, its values and the way it went."""
    world, rng = World(s), np.random.default_rng(s.seed)
    top, seen = float(world.best()[0][START]), shown(s.episodes, 70)
    lazy = float(world.worth(np.full((CELLS, 4), 0.25))[START])
    for episode, (policy, values, path, facts) in enumerate(learner(s, world, rng)):
        if episode in seen:
            worth = float(world.worth(policy)[START])
            end = (
                {"G": "Goal reached.", "X": "It fell into a pit."}.get(
                    FLAT[path[-1]], "Step limit reached."
                )
                if episode
                else ""
            )
            yield Frame(
                episode,
                f"Yellow: the path in this episode. {end}" if episode else "Untrained.",
                _ground(values, policy, path),
                [
                    (number(worth), "expected return of the policy (exact)"),
                    (number(top), "expected return of the optimal policy"),
                ],
                {"expected return": {"now": worth, "optimal": top, "random policy": lazy}},
                {"Steps in this episode": str(len(path) - 1), **facts},
                BOX,
            )


def _begin(rng) -> int:
    """An episode may begin on any free field, so that the goal is found now and then."""
    return int(rng.choice(np.flatnonzero(~(WALLS | ENDS))))


def _curious(q, place, rng, s):
    if rng.random() < s.curious:
        return int(rng.integers(4))
    top = np.flatnonzero(q[place] >= q[place].max() - 1e-12)
    return int(top[rng.integers(len(top))])


def monte_carlo(s, world, rng):
    q, count = np.zeros((CELLS, 4)), np.zeros((CELLS, 4))
    yield greedy(q), q.max(axis=1), [START], {}
    for _ in range(s.episodes):
        place = _begin(rng)
        path, moves, gains, done = [place], [], [], False
        while not done and len(path) <= LONGEST:
            move = _curious(q, place, rng, s)
            place, gain, done = world.step(place, move, rng)
            path.append(place)
            moves.append(move)
            gains.append(gain)
        after = 0.0
        for place, move, gain in zip(path[-2::-1], moves[::-1], gains[::-1], strict=True):
            after = gain + LATER * after
            count[place, move] += 1
            q[place, move] += max(1 / count[place, move], s.rate) * (after - q[place, move])
        yield greedy(q), q.max(axis=1), path, {"Learns from": "complete episodes"}


def double_q(s, world, rng):
    tables = np.zeros((2, CELLS, 4))
    yield greedy(tables.sum(axis=0)), tables[0].max(axis=1), [START], {}
    for _ in range(s.episodes):
        place = _begin(rng)
        path, done = [place], False
        while not done and len(path) <= LONGEST:
            move = _curious(tables.sum(axis=0), place, rng, s)
            new, gain, done = world.step(place, move, rng)
            one = int(rng.integers(2))
            # One table chooses the best move, the other one says what it is worth.
            later = 0 if done else tables[1 - one, new, tables[one, new].argmax()]
            tables[one, place, move] += s.rate * (gain + LATER * later - tables[one, place, move])
            place = new
            path.append(place)
        q = tables.mean(axis=0)
        yield (
            greedy(q),
            q.max(axis=1),
            path,
            {
                "Difference between the two tables": number(
                    float(np.abs(tables[0] - tables[1]).max())
                )
            },
        )


def dyna(s, world, rng):
    q, known, order = np.zeros((CELLS, 4)), {}, []
    yield greedy(q), q.max(axis=1), [START], {}

    def learn(place, move, new, gain, done):
        later = 0 if done else q[new].max()
        q[place, move] += s.rate * (gain + LATER * later - q[place, move])

    dreamed = 0
    for _ in range(s.episodes):
        place = _begin(rng)
        path, done = [place], False
        while not done and len(path) <= LONGEST:
            move = _curious(q, place, rng, s)
            new, gain, done = world.step(place, move, rng)
            learn(place, move, new, gain, done)
            if (place, move) not in known:
                order.append((place, move))
            known[place, move] = (new, gain, done)
            for _ in range(s.dreams):
                was = order[rng.integers(len(order))]
                learn(*was, *known[was])
                dreamed += 1
            place = new
            path.append(place)
        yield greedy(q), q.max(axis=1), path, {"Planning steps so far": str(dreamed)}


def _softmax(likes):
    z = np.exp(likes - likes.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def reinforce(s, world, rng):
    likes, usual = np.zeros((CELLS, 4)), np.zeros(CELLS)
    yield _softmax(likes), usual, [START], {}
    for _ in range(s.episodes):
        place = _begin(rng)
        path, moves, gains, done = [place], [], [], False
        while not done and len(path) <= LONGEST:
            move = int(min((_softmax(likes[place]).cumsum() < rng.random()).sum(), 3))
            place, gain, done = world.step(place, move, rng)
            path.append(place)
            moves.append(move)
            gains.append(gain)
        after = 0.0
        for place, move, gain in zip(path[-2::-1], moves[::-1], gains[::-1], strict=True):
            after = gain + LATER * after
            better = after - usual[place]
            usual[place] += s.critic * better
            likes[place] += s.rate * better * ((np.arange(4) == move) - _softmax(likes[place]))
        yield _softmax(likes), usual.copy(), path, {"Learns from": "complete episodes"}


def actor_critic(s, world, rng):
    likes, values = np.zeros((CELLS, 4)), np.zeros(CELLS)
    yield _softmax(likes), values, [START], {}
    for _ in range(s.episodes):
        place = _begin(rng)
        path, done, surprise = [place], False, 0.0
        while not done and len(path) <= LONGEST:
            chances = _softmax(likes[place])
            move = int(min((chances.cumsum() < rng.random()).sum(), 3))
            new, gain, done = world.step(place, move, rng)
            error = gain + LATER * values[new] * (not done) - values[place]
            values[place] += s.critic * error
            likes[place] += s.rate * error * ((np.arange(4) == move) - chances)
            place, surprise = new, surprise + abs(error)
            path.append(place)
        yield (
            _softmax(likes),
            values.copy(),
            path,
            {"TD error of the critic": number(surprise / (len(path) - 1))},
        )


def eyes():
    """What a network sees of every place: its two coordinates as waves, so that neighbours can differ."""
    row, column = np.divmod(np.arange(CELLS), COLUMNS)
    see = np.column_stack([row / (ROWS - 1), column / (COLUMNS - 1)]) * 2 - 1
    return np.concatenate(
        [np.sin(see * f) for f in (1, 2, 4)] + [np.cos(see * f) for f in (1, 2, 4)], axis=1
    )


def clipped(new, old, better, clip):
    """The loss of PPO. Beyond the clip a move brings nothing more, so nothing pulls it further."""
    ratio = (new - Value(old)).exp()
    held = np.clip(ratio.data, 1 - clip, 1 + clip) * better
    free = ratio.data * better <= held
    return -((ratio * Value(better * free)).sum() + float(held[~free].sum())) * (1 / len(better))


def ppo(s, world, rng):
    """One network says what to do, another one what a place is worth. Both learn from a few episodes at a time."""
    see = eyes()
    actor = Layers((see.shape[1], s.neurons, s.neurons, 4), rng, last=0.01)
    critic = Layers((see.shape[1], s.neurons, s.neurons, 1), rng, last=0.1)
    adam = Adam(actor.weights + critic.weights, s.rate)
    chances, values = np.exp(actor(see).log_chances().data), critic(see).data[:, 0]
    kept, facts = [], {}
    yield chances, values, [START], {}
    for episode in range(1, s.episodes + 1):
        place = _begin(rng)
        path, done, steps = [place], False, []
        while not done and len(path) <= LONGEST:
            move = int(min((chances[place].cumsum() < rng.random()).sum(), 3))
            new, gain, done = world.step(place, move, rng)
            steps.append((place, move, gain + LATER * values[new] * (not done) - values[place]))
            place = new
            path.append(place)
        # Every move answers for the surprises after it, the later the less.
        after = 0.0
        for was, move, surprise in reversed(steps):
            after = surprise + LATER * 0.95 * after
            kept.append((was, move, after, after + values[was]))
        if episode % s.together == 0:
            was, moves, better, goal = (np.array(one) for one in zip(*kept, strict=True))
            old = np.log(chances[was, moves])
            better = (better - better.mean()) / (better.std() + 1e-8)
            for _ in range(s.rounds):
                told = actor(see[was]).log_chances()
                new = told[np.arange(len(was)), moves]
                missed = critic(see[was])[:, 0] - Value(goal)
                mixed = -(told.exp() * told).sum() * (1 / len(was))
                loss = clipped(new, old, better, s.clip) + (missed * missed).mean() * 0.5
                adam.step(loss - mixed * 0.01, longest=0.5)
            chances, values = np.exp(actor(see).log_chances().data), critic(see).data[:, 0]
            ratio = chances[was, moves] / np.exp(old)
            facts = {
                "Steps in the last batch": str(len(was)),
                "Clipped samples": f"{100 * (np.abs(ratio - 1) > s.clip).mean():.0f} %",
            }
            kept = []
        yield chances, values, path, facts


def deep_q(s, world, rng):
    """The table is replaced by a network that sees only the two coordinates of a place."""
    see = eyes()
    net = Layers((see.shape[1], s.neurons, s.neurons, 4), rng, last=0.1)
    adam, memory, steps = Adam(net.weights, s.rate), [], 0
    q = net(see).data
    old = q
    yield greedy(q), q.max(axis=1), [START], {}
    for _ in range(s.episodes):
        place = _begin(rng)
        path, done = [place], False
        while not done and len(path) <= LONGEST:
            move = _curious(q, place, rng, s)
            new, gain, done = world.step(place, move, rng)
            memory.append((place, move, gain, new, done))
            place, steps = new, steps + 1
            path.append(place)
            if len(memory) >= 32:
                some = [
                    memory[i] for i in rng.integers(max(len(memory) - 3000, 0), len(memory), 32)
                ]
                was, moves, gains, after, ended = (np.array(one) for one in zip(*some, strict=True))
                goal = gains + LATER * old[after].max(axis=1) * ~ended
                missed = net(see[was])[np.arange(32), moves] - Value(goal)
                adam.step((missed * missed).mean(), longest=5.0)
                q = net(see).data
            if steps % 200 == 0:
                old = q  # the goal stands still for 200 steps
        yield (
            greedy(q),
            q.max(axis=1),
            path,
            {
                "Weights": str(sum(w.data.size for w in net.weights)),
                "Replay buffer": str(min(len(memory), 3000)),
            },
        )


def tree_search(s):
    """MCTS: thinks before every move by playing on in its head. It learns nothing for later."""
    world, rng = World(s), np.random.default_rng(s.seed)
    truth, best_q = world.best()
    place, path, step = START, [START], 0
    for turn in range(LONGEST):
        count, total = np.zeros((CELLS, 4)), np.zeros((CELLS, 4))
        keep = {1, s.thoughts // 4, s.thoughts // 2, s.thoughts} if turn < 3 else {s.thoughts}
        for thought in range(1, s.thoughts + 1):
            now, way, done, after, depth = place, [], False, 0.0, 0
            while not done and depth < 40:
                tried = count[now].sum()
                if count[now].min() == 0:
                    move = int(rng.choice(np.flatnonzero(count[now] == 0)))
                else:
                    move = int(
                        (
                            total[now] / count[now] + s.bold * np.sqrt(np.log(tried) / count[now])
                        ).argmax()
                    )
                fresh = count[now, move] == 0
                new, gain, done = world.step(now, move, rng)
                way.append((now, move, gain))
                now, depth = new, depth + 1
                if fresh:
                    break
            # From the new place on it walks by chance.
            share = 1.0
            while not done and depth < 40:
                now, gain, done = world.step(now, int(rng.integers(4)), rng)
                share, depth = share * LATER, depth + 1
                after += share * gain / LATER
            # A field it came back to counts once. Otherwise running into a wall looks popular.
            first = {was: k for k, (was, _, _) in reversed([*enumerate(way)])}
            for k, (was, move, gain) in reversed([*enumerate(way)]):
                after = gain + LATER * after
                if first[was] == k:
                    count[was, move] += 1
                    total[was, move] += after
            if thought in keep:
                step += 1
                visits = np.sqrt(count.sum(axis=1) / count.sum(axis=1).max())
                share_of = np.zeros((CELLS, 4))
                share_of[place] = count[place] / count[place].sum()
                said = float(total[place].sum() / count[place].sum())
                yield Frame(
                    step,
                    f"Move {turn + 1}: {thought} simulations. The darker a cell, the more often it was visited in them.",
                    _ground(visits, share_of, path),
                    [
                        (number(said), "expected return from here"),
                        (number(float(truth[place])), "optimal return from here"),
                    ],
                    {
                        "expected return from the current cell": {
                            "expected": said,
                            "optimal": float(truth[place]),
                        }
                    },
                    {
                        "Real steps": str(turn),
                        "Loss from the chosen move": number(
                            float(best_q[place].max() - best_q[place, count[place].argmax()])
                        ),
                    },
                    BOX,
                )
        place, _, done = world.step(place, int(count[place].argmax()), rng)
        path.append(place)
        if done:
            break
    end = (
        "Goal reached."
        if place == GOAL
        else "It fell into a pit."
        if done
        else "Step limit reached."
    )
    yield Frame(
        step + 1,
        end,
        _ground(np.zeros(CELLS), None, path),
        [(str(len(path) - 1), "moves"), (str(s.thoughts), "simulations before each move")],
        {},
        {},
        BOX,
    )


def _with(learner):
    return lambda s: _teach(s, learner)


def _episodes(usual, most):
    return Dial("episodes", "Episodes", usual, 5, most, whole=True)


CURIOUS = Dial("curious", "Exploration rate ε", 0.15, 0, 1)
CRITIC = Dial("critic", "Learning rate of the critic", 0.2, 0.01, 1, fine=True)
SEED = Dial("seed", "Seed", 0, 0, 99, whole=True)

WORLD = Lab(
    "Reinforcement learning algorithms",
    "An agent learns to reach the goal in an unknown grid world. The arrows show the policy, the colours the estimated value of each cell. The expected return of the policy is computed exactly.",
    {
        "actor_critic": Method(
            "Actor-critic",
            "The critic learns the value of each cell, the actor the policy. The TD error of the critic updates both after every step.",
            _with(actor_critic),
            (
                _episodes(300, 600),
                Dial("rate", "Learning rate of the actor", 0.4, 0.01, 2, fine=True),
                CRITIC,
                SEED,
            ),
        ),
        "reinforce": Method(
            "Policy gradient (REINFORCE)",
            "After a complete episode, the probability of each action is increased or decreased in proportion to how much better than expected the return was.",
            _with(reinforce),
            (
                _episodes(300, 600),
                Dial("rate", "Learning rate", 0.3, 0.01, 2, fine=True),
                CRITIC,
                SEED,
            ),
        ),
        "ppo": Method(
            "PPO",
            "Actor and critic are neural networks. They are trained several times on the same batch of episodes, and clipping limits how far the policy can move away from the old one.",
            _with(ppo),
            (
                _episodes(500, 600),
                Dial("together", "Episodes per batch", 16, 1, 30, whole=True),
                Dial("rounds", "Epochs per batch", 8, 1, 20, whole=True),
                Dial("clip", "Clip range", 0.2, 0.02, 1, fine=True),
                Dial("neurons", "Neurons per layer", 32, 4, 64, whole=True),
                Dial("rate", "Learning rate", 0.004, 0.0001, 0.05, fine=True),
                SEED,
            ),
        ),
        "deep_q": Method(
            "Deep Q-network (DQN)",
            "Q-learning with a neural network instead of a table. It trains on random samples from a replay buffer, with a target network that is updated only from time to time.",
            _with(deep_q),
            (
                _episodes(200, 300),
                Dial("neurons", "Neurons per layer", 32, 4, 64, whole=True),
                Dial("rate", "Learning rate", 0.003, 0.0001, 0.05, fine=True),
                CURIOUS,
                Dial("seed", "Seed", 1, 0, 99, whole=True),
            ),
        ),
        "dyna": Method(
            "Dyna-Q",
            "Q-learning with planning: after every real step it also updates from remembered transitions. It needs far fewer episodes.",
            _with(dyna),
            (
                _episodes(100, 400),
                Dial("dreams", "Planning steps per real step", 10, 0, 50, whole=True),
                Dial("rate", "Learning rate", 0.05, 0.01, 1, fine=True),
                CURIOUS,
                SEED,
            ),
        ),
        "double_q": Method(
            "Double Q-learning",
            "Two tables: one selects the best action, the other evaluates it. This avoids the overestimation of ordinary Q-learning.",
            _with(double_q),
            (
                _episodes(400, 1000),
                Dial("rate", "Learning rate", 0.2, 0.01, 1, fine=True),
                CURIOUS,
                SEED,
            ),
        ),
        "monte_carlo": Method(
            "Monte Carlo",
            "Waits for the end of an episode and averages the actual returns. No bootstrapping from its own estimates.",
            _with(monte_carlo),
            (
                _episodes(400, 1000),
                Dial("rate", "Minimum step size", 0.02, 0, 1, fine=True),
                Dial("curious", "Exploration rate ε", 0.3, 0, 1),
                SEED,
            ),
        ),
        "tree_search": Method(
            "Monte Carlo tree search (MCTS)",
            "Knows the rules of the environment and plans before every move: it simulates games and explores promising branches more deeply.",
            tree_search,
            (
                Dial("thoughts", "Simulations per move", 400, 8, 600, whole=True),
                Dial("bold", "Exploration constant", 0.7, 0, 3),
                SEED,
            ),
        ),
    },
    (
        Dial("slip", "Slip probability", 0.1, 0, 0.6),
        Dial("cost", "Cost per step", 0.02, 0, 0.2),
    ),
    (
        Example(
            "Actor-critic",
            "The colours are the critic, the arrows the actor. The value propagates backwards from the goal.",
            "actor_critic",
        ),
        Example(
            "PPO",
            "Eight epochs over the same 16 episodes. Clipping removes the gradient once the probability of an action has changed by a fifth, so a single lucky episode cannot change the policy too much.",
            "ppo",
        ),
        Example(
            "Dyna-Q",
            "After every real step it also learns from 30 remembered ones. The policy is good after a few episodes.",
            "dyna",
            {"dreams": 30},
        ),
        Example(
            "Slippery floor",
            "A third of the moves goes in a wrong direction. The optimal policy now keeps away from the pits, although the path is longer.",
            "double_q",
            {"slip": 0.35, "episodes": 1000},
        ),
        Example(
            "Planning instead of learning",
            "MCTS has no experience in this world, but it knows the rules. Watch which cells it simulates before each move.",
            "tree_search",
        ),
    ),
    rules=False,
)
