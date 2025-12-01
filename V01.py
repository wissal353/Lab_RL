import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ============================================
# ENVIRONNEMENT
# ============================================

class GridEnvironment:
    def __init__(self, grid_size=5):
        self.grid_size = grid_size
        self.start = (0, 0)
        self.goal = (4, 4)
        self.obstacles = [(1, 1), (2, 2)]
        self.agent_pos = self.start
        
    def reset(self):
        self.agent_pos = self.start
        return self.agent_pos
    
    def step(self, action):
        # 0=haut, 1=bas, 2=gauche, 3=droite
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        move = moves[action]
        new_pos = (self.agent_pos[0] + move[0], self.agent_pos[1] + move[1])
        
        # Vérifier si valide
        if self._is_valid(new_pos):
            self.agent_pos = new_pos
        
        reward = self._get_reward(self.agent_pos)
        done = (self.agent_pos == self.goal or self.agent_pos in self.obstacles)
        
        return self.agent_pos, reward, done
    
    def _is_valid(self, pos):
        row, col = pos
        in_bounds = 0 <= row < self.grid_size and 0 <= col < self.grid_size
        not_obstacle = pos not in self.obstacles
        return in_bounds and not_obstacle
    
    def _get_reward(self, pos):
        if pos == self.goal:
            return 100
        elif pos in self.obstacles:
            return -100
        else:
            return -1


# ============================================
# AGENT RANDOM (Baseline)
# ============================================

class RandomAgent:
    def __init__(self, grid_size, n_actions=4):
        self.grid_size = grid_size
        self.n_actions = n_actions
        self.values = np.zeros((grid_size, grid_size))
        
    def choose_action(self, state):
        return np.random.randint(0, self.n_actions)
    
    def learn(self, state, action, reward, next_state, done):
        pass  # Random agent doesn't learn
    
    def decay_epsilon(self):
        pass
    
    def get_values(self):
        return self.values


# ============================================
# VALUE ITERATION AGENT
# ============================================

class ValueIterationAgent:
    def __init__(self, grid_size, n_actions=4):
        self.grid_size = grid_size
        self.n_actions = n_actions
        self.values = np.zeros((grid_size, grid_size))
        self.discount = 0.9
        self.epsilon = 0.3  # For exploration during execution
        self.iterations = 0
        
    def value_iteration_step(self, env):
        """Une étape de Value Iteration"""
        new_values = np.zeros((self.grid_size, self.grid_size))
        
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if (i, j) == env.goal:
                    new_values[i, j] = 100
                elif (i, j) in env.obstacles:
                    new_values[i, j] = -100
                else:
                    # Calculer la valeur de chaque action possible
                    action_values = []
                    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    
                    for move in moves:
                        next_pos = (i + move[0], j + move[1])
                        if env._is_valid(next_pos):
                            next_row, next_col = next_pos
                            reward = env._get_reward(next_pos)
                            value = reward + self.discount * self.values[next_row, next_col]
                            action_values.append(value)
                        else:
                            # Si invalide, rester sur place
                            action_values.append(-1 + self.discount * self.values[i, j])
                    
                    new_values[i, j] = max(action_values)
        
        self.values = new_values
        self.iterations += 1
    
    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.n_actions)
        
        # Choisir l'action qui mène à l'état avec la meilleure valeur
        row, col = state
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        best_action = 0
        best_value = float('-inf')
        
        for action, move in enumerate(moves):
            next_pos = (row + move[0], col + move[1])
            if 0 <= next_pos[0] < self.grid_size and 0 <= next_pos[1] < self.grid_size:
                value = self.values[next_pos[0], next_pos[1]]
                if value > best_value:
                    best_value = value
                    best_action = action
        
        return best_action
    
    def learn(self, state, action, reward, next_state, done):
        pass  # Learning happens in value_iteration_step
    
    def decay_epsilon(self):
        self.epsilon = max(0.1, self.epsilon * 0.995)
    
    def get_values(self):
        return self.values


# ============================================
# AGENT Q-LEARNING
# ============================================

class QLearningAgent:
    def __init__(self, grid_size, n_actions=4):
        self.q_table = np.zeros((grid_size, grid_size, n_actions))
        self.learning_rate = 0.1
        self.discount = 0.9
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        
    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(0, 4)
        else:
            row, col = state
            return np.argmax(self.q_table[row, col])
    
    def learn(self, state, action, reward, next_state, done):
        row, col = state
        current_q = self.q_table[row, col, action]
        
        if done:
            target_q = reward
        else:
            next_row, next_col = next_state
            max_next_q = np.max(self.q_table[next_row, next_col])
            target_q = reward + self.discount * max_next_q
        
        self.q_table[row, col, action] += self.learning_rate * (target_q - current_q)
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_values(self):
        return np.max(self.q_table, axis=2)


# ============================================
# VISUALISATION
# ============================================

def draw_grid(env, agent, episode, total_episodes, agent_type):
    """Dessiner la grille avec agent et valeurs"""
    plt.clf()
    
    ax = plt.gca()
    ax.set_xlim(0, env.grid_size)
    ax.set_ylim(0, env.grid_size)
    ax.set_aspect('equal')
    
    title = f'{agent_type} | Episode {episode}/{total_episodes}'
    if hasattr(agent, 'epsilon'):
        title += f' | Epsilon: {agent.epsilon:.2f}'
    if hasattr(agent, 'iterations'):
        title += f' | VI Iterations: {agent.iterations}'
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    
    values = agent.get_values()
    
    for i in range(env.grid_size):
        for j in range(env.grid_size):
            value = values[i, j]
            color = 'white'
            
            if (i, j) == env.goal:
                color = 'green'
            elif (i, j) in env.obstacles:
                color = 'red'
            elif value > 0:
                intensity = min(value / 100, 1)
                color = (1, 1, 1-intensity)
            
            rect = patches.Rectangle((j, i), 1, 1, 
                                     linewidth=2, edgecolor='black', 
                                     facecolor=color, alpha=0.7)
            ax.add_patch(rect)
            
            if (i, j) not in env.obstacles:
                ax.text(j + 0.5, i + 0.3, f'{value:.1f}',
                       ha='center', va='center', 
                       fontsize=10, fontweight='bold', color='black')
            
            if (i, j) == env.goal:
                ax.text(j + 0.5, i + 0.7, '🎯', ha='center', va='center', fontsize=16)
            elif (i, j) in env.obstacles:
                ax.text(j + 0.5, i + 0.5, '🚫', ha='center', va='center', fontsize=16)
    
    agent_row, agent_col = env.agent_pos
    agent_circle = patches.Circle((agent_col + 0.5, agent_row + 0.5), 
                                  0.35, color='blue', zorder=10, linewidth=2, edgecolor='darkblue')
    ax.add_patch(agent_circle)
    
    plt.draw()
    plt.pause(0.05)


# ============================================
# ENTRAÎNEMENT
# ============================================

def train_agent(agent_type, total_episodes=50):
    env = GridEnvironment()
    
    if agent_type == "Random":
        agent = RandomAgent(env.grid_size)
    elif agent_type == "Value Iteration":
        agent = ValueIterationAgent(env.grid_size)
    else:  # Q-Learning
        agent = QLearningAgent(env.grid_size)
    
    plt.ion()
    fig = plt.figure(figsize=(8, 8))
    
    successes = 0
    
    for episode in range(total_episodes):
        # Pour Value Iteration, faire plusieurs étapes avant de jouer
        if agent_type == "Value Iteration" and episode % 5 == 0:
            for _ in range(10):
                agent.value_iteration_step(env)
        
        state = env.reset()
        done = False
        steps = 0
        max_steps = 50
        
        while not done and steps < max_steps:
            draw_grid(env, agent, episode + 1, total_episodes, agent_type)
            
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            
            state = next_state
            steps += 1
        
        draw_grid(env, agent, episode + 1, total_episodes, agent_type)
        
        if done and env.agent_pos == env.goal:
            successes += 1
            plt.title(f'✅ BUT ATTEINT! | {agent_type} | Episode {episode + 1}', 
                     fontsize=14, fontweight='bold', color='green')
            plt.pause(0.3)
        
        agent.decay_epsilon()
        
        if (episode + 1) % 10 == 0:
            success_rate = (successes / (episode + 1)) * 100
            print(f"{agent_type} - Episode {episode + 1}/{total_episodes} | "
                  f"Success Rate: {success_rate:.1f}% | Steps: {steps}")
    
    plt.ioff()
    plt.close()
    
    return successes / total_episodes


# ============================================
# LANCER LES 3 MÉTHODES
# ============================================

print("🤖 COMPARAISON DES MÉTHODES D'APPRENTISSAGE")
print("=" * 60)
print("\nTu vas voir 3 approches différentes:")
print("1️⃣  RANDOM: Actions aléatoires (baseline)")
print("2️⃣  VALUE ITERATION: Calcul des valeurs optimales")
print("3️⃣  Q-LEARNING: Apprentissage par expérience\n")
print("⏳ Démarrage...\n")

# Entraîner les 3 agents
results = {}

print("\n" + "="*60)
print("PHASE 1: AGENT RANDOM")
print("="*60)
results['Random'] = train_agent("Random", total_episodes=30)

print("\n" + "="*60)
print("PHASE 2: VALUE ITERATION")
print("="*60)
results['Value Iteration'] = train_agent("Value Iteration", total_episodes=30)

print("\n" + "="*60)
print("PHASE 3: Q-LEARNING")
print("="*60)
results['Q-Learning'] = train_agent("Q-Learning", total_episodes=50)

# Afficher les résultats finaux
print("\n" + "="*60)
print("📊 RÉSULTATS FINAUX")
print("="*60)
for method, success_rate in results.items():
    print(f"{method:20s}: {success_rate*100:5.1f}% de succès")
print("="*60)
