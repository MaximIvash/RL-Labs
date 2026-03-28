import numpy as np

try:
    from gymnasium.utils import seeding
except ImportError:
    from gym.utils import seeding

try:
    from graphviz import Digraph
    import graphviz  # noqa: F401

    has_graphviz = True
except ImportError:
    has_graphviz = False


class MDP:
    def __init__(self, transition_probs, rewards, initial_state=None, seed=None):
        """
        transition_probs[s][a][s_next] = P(s_next | s, a)
        rewards[s][a][s_next] = r(s, a, s_next)
        """
        self._check_param_consistency(transition_probs, rewards)
        self._transition_probs = transition_probs
        self._rewards = rewards
        self._initial_state = initial_state
        self.n_states = len(transition_probs)
        self.np_random, _ = seeding.np_random(seed)
        self.reset()

    def get_all_states(self):
        return tuple(self._transition_probs.keys())

    def get_possible_actions(self, state):
        return tuple(self._transition_probs.get(state, {}).keys())

    def is_terminal(self, state):
        return len(self.get_possible_actions(state)) == 0

    def get_next_states(self, state, action):
        assert action in self.get_possible_actions(state), (
            f"cannot do action {action} from state {state}"
        )
        return self._transition_probs[state][action]

    def get_transition_prob(self, state, action, next_state):
        return self.get_next_states(state, action).get(next_state, 0.0)

    def get_reward(self, state, action, next_state):
        assert action in self.get_possible_actions(state), (
            f"cannot do action {action} from state {state}"
        )
        return self._rewards.get(state, {}).get(action, {}).get(next_state, 0.0)

    def reset(self):
        if self._initial_state is None:
            self._current_state = self.np_random.choice(tuple(self._transition_probs.keys()))
        elif self._initial_state in self._transition_probs:
            self._current_state = self._initial_state
        elif callable(self._initial_state):
            self._current_state = self._initial_state()
        else:
            raise ValueError(
                "initial state should be either a state or a callable returning a state"
            )
        return self._current_state

    def step(self, action):
        possible_states, probs = zip(*self.get_next_states(self._current_state, action).items())
        next_state = possible_states[
            self.np_random.choice(np.arange(len(possible_states)), p=probs)
        ]
        reward = self.get_reward(self._current_state, action, next_state)
        done = self.is_terminal(next_state)
        self._current_state = next_state
        return next_state, reward, done, {}

    def render(self):
        print(f"Currently at {self._current_state}")

    def _check_param_consistency(self, transition_probs, rewards):
        for state, actions in transition_probs.items():
            assert isinstance(actions, dict), (
                f"transition_probs for {state} should be dict, got {type(actions)}"
            )
            for action, next_state_probs in actions.items():
                assert isinstance(next_state_probs, dict), (
                    f"transition_probs for {state}, {action} should be dict, "
                    f"got {type(next_state_probs)}"
                )
                assert next_state_probs, f"from state {state} action {action} leads nowhere"
                sum_probs = sum(next_state_probs.values())
                assert abs(sum_probs - 1.0) <= 1e-10, (
                    f"probabilities for {state}, {action} sum to {sum_probs}, expected 1.0"
                )

        for state, actions in rewards.items():
            assert isinstance(actions, dict), (
                f"rewards for {state} should be dict, got {type(actions)}"
            )
            for action, rewards_map in actions.items():
                assert isinstance(rewards_map, dict), (
                    f"rewards for {state}, {action} should be dict, got {type(rewards_map)}"
                )


class FrozenLakeEnv(MDP):
    MAPS = {
        "4x4": [
            "SFFF",
            "FHFH",
            "FFFH",
            "HFFG",
        ],
        "8x8": [
            "SFFFFFFF",
            "FFFFFFFF",
            "FFFHFFFF",
            "FFFFFHFF",
            "FFFHFFFF",
            "FHHFFFHF",
            "FHFFHFHF",
            "FFFHFFFG",
        ],
    }

    def __init__(self, desc=None, map_name="4x4", slip_chance=0.2, seed=None):
        if desc is None and map_name is None:
            raise ValueError("Must provide either desc or map_name")
        if desc is None:
            desc = self.MAPS[map_name]

        assert "".join(desc).count("S") == 1, "map must contain exactly one start state"
        assert all(c in "SFHG" for c in "".join(desc)), "invalid cell type in map"

        self.desc = np.asarray(list(map(list, desc)), dtype=str)

        nrow, ncol = self.desc.shape
        states = [(i, j) for i in range(nrow) for j in range(ncol)]
        actions = ["left", "down", "right", "up"]

        initial_state = states[np.array(self.desc == "S").ravel().argmax()]

        def move(row, col, action_name):
            if action_name == "left":
                col = max(col - 1, 0)
            elif action_name == "down":
                row = min(row + 1, nrow - 1)
            elif action_name == "right":
                col = min(col + 1, ncol - 1)
            elif action_name == "up":
                row = max(row - 1, 0)
            else:
                raise ValueError(f"invalid action: {action_name}")
            return row, col

        transition_probs = {state: {} for state in states}
        rewards = {state: {} for state in states}

        for row, col in states:
            if self.desc[row, col] in {"G", "H"}:
                continue

            for action_idx, action in enumerate(actions):
                transition_probs[(row, col)][action] = {}
                rewards[(row, col)][action] = {}

                for movement_idx in (
                    (action_idx - 1) % len(actions),
                    action_idx,
                    (action_idx + 1) % len(actions),
                ):
                    movement = actions[movement_idx]
                    new_row, new_col = move(row, col, movement)
                    prob = 1.0 - slip_chance if movement == action else slip_chance / 2.0
                    if prob == 0:
                        continue

                    next_state = (new_row, new_col)
                    transition_probs[(row, col)][action][next_state] = (
                        transition_probs[(row, col)][action].get(next_state, 0.0) + prob
                    )

                    if self.desc[new_row, new_col] == "G":
                        rewards[(row, col)][action][next_state] = 1.0

        super().__init__(transition_probs, rewards, initial_state=initial_state, seed=seed)

    def render(self):
        desc_copy = np.copy(self.desc)
        row, col = self._current_state
        desc_copy[row, col] = "*"
        print("\n".join("".join(line) for line in desc_copy), end="\n\n")


def plot_graph(mdp, s_node_size="1.5", a_node_size="0.5", rankdir="LR"):
    graph = Digraph(name="MDP")
    graph.attr(rankdir=rankdir)

    s_node_attrs = {
        "shape": "doublecircle",
        "color": "#85ff75",
        "style": "filled",
        "width": str(s_node_size),
        "height": str(s_node_size),
        "fontname": "Arial",
        "fontsize": "24",
    }
    a_node_attrs = {
        "shape": "circle",
        "color": "lightpink",
        "style": "filled",
        "width": str(a_node_size),
        "height": str(a_node_size),
        "fontname": "Arial",
        "fontsize": "20",
    }
    s_a_edge_attrs = {"style": "bold", "color": "red", "ratio": "auto"}
    a_s_edge_attrs = {
        "style": "dashed",
        "color": "blue",
        "ratio": "auto",
        "fontname": "Arial",
        "fontsize": "16",
    }

    for state in mdp._transition_probs:
        graph.node(str(state), **s_node_attrs)

    for state in mdp._transition_probs:
        for action in mdp.get_possible_actions(state):
            action_node = f"{state}-{action}"
            graph.node(action_node, label=str(action), **a_node_attrs)
            graph.edge(str(state), action_node, **s_a_edge_attrs)

            for next_state in mdp.get_next_states(state, action):
                probability = mdp.get_transition_prob(state, action, next_state)
                reward = mdp.get_reward(state, action, next_state)
                if reward != 0:
                    label = f"p = {probability} reward = {reward}"
                else:
                    label = f"p = {probability}"
                graph.edge(action_node, str(next_state), label=label, **a_s_edge_attrs)

    return graph


def plot_graph_with_state_values(mdp, state_values):
    graph = plot_graph(mdp)
    for state in mdp._transition_probs:
        graph.node(str(state), label=f"{state}\nV = {state_values[state]:.4f}")
    return graph


def get_optimal_action_for_plot(mdp, state_values, state, get_action_value, gamma=0.9):
    if mdp.is_terminal(state):
        return None
    actions = mdp.get_possible_actions(state)
    q_values = [get_action_value(mdp, state_values, state, action, gamma) for action in actions]
    return actions[int(np.argmax(q_values))]


def plot_graph_optimal_strategy_and_state_values(mdp, state_values, get_action_value, gamma=0.9):
    graph = plot_graph_with_state_values(mdp, state_values)
    opt_edge_attrs = {
        "style": "bold",
        "color": "green",
        "ratio": "auto",
        "penwidth": "6",
    }

    for state in mdp._transition_probs:
        optimal_action = get_optimal_action_for_plot(
            mdp, state_values, state, get_action_value, gamma
        )
        if optimal_action is not None:
            graph.edge(str(state), f"{state}-{optimal_action}", **opt_edge_attrs)

    return graph
