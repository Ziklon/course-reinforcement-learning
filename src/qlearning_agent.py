from tile_coder import TileCoder
from collections import defaultdict
import numpy as np

class QLearningAgent:
    def __init__(self, action_space, state_bounds,
                 alpha=0.1, gamma=0.99,
                 epsilon=1.0, epsilon_decay=0.999, epsilon_min=0.01):
        self.action_space  = action_space
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min   = epsilon_min

       
        num_dims = len(state_bounds)
        self.tile_coder = TileCoder(
            num_tilings=8,
            tiles_per_dim=8,
            state_bounds=state_bounds
        )
        # diccionario disperso de pesos Q
        self.q_weights = defaultdict(float)

    def get_q_value(self, state, action):
        active = self.tile_coder.get_active_tiles(state)
        return sum(self.q_weights[(tile,action)] for tile in active)

    def choose_action(self, state):
        # política ε-greedy
        if np.random.rand() < self.epsilon:
            return self.action_space.sample()
        qs = [self.get_q_value(state,a) for a in range(self.action_space.n)]
        return int(np.argmax(qs))

    def update(self, state, action, reward, next_state):
        # 1) Q(s,a)
        q_sa = self.get_q_value(state, action)
        # 2) max_a' Q(s',a')  ← off-policy
        q_max_next = max(
            self.get_q_value(next_state, a)
            for a in range(self.action_space.n)
        )
        # 3) TD target y error
        td_target = reward + self.gamma * q_max_next
        td_error  = td_target - q_sa
        # 4) actualizar pesos de cada tesela activa
        active = self.tile_coder.get_active_tiles(state)
        delta  = (self.alpha * td_error) / self.tile_coder.num_tilings
        for tile in active:
            self.q_weights[(tile,action)] += delta

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon*self.epsilon_decay)
