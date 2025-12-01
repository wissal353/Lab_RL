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
        """Reset l'agent ET génère un nouveau but aléatoire"""
        self.agent_pos = self.start
        
        # Générer un nouveau but aléatoire
        while True:
            new_goal = (np.random.randint(0, self.grid_size), 
                       np.random.randint(0, self.grid_size))
            # S'assurer que le but n'est pas sur le départ ou les obstacles
            if (new_goal != self.start and 
                new_goal not in self.obstacles):
                self.goal = new_goal
                break
        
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
# AGENT Q-LEARNING
# ============================================

class QLearningAgent:
    def __init__(self, grid_size, n_actions=4):
        # Q-table : valeur de chaque action pour chaque case
        self.q_table = np.zeros((grid_size, grid_size, n_actions))
        self.learning_rate = 0.1
        self.discount = 0.9
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        
    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(0, 4)  # Explorer
        else:
            row, col = state
            return np.argmax(self.q_table[row, col])  # Exploiter
    
    def learn(self, state, action, reward, next_state, done):
        row, col = state
        current_q = self.q_table[row, col, action]
        
        if done:
            target_q = reward
        else:
            next_row, next_col = next_state
            max_next_q = np.max(self.q_table[next_row, next_col])
            target_q = reward + self.discount * max_next_q
        
        # FORMULE Q-LEARNING
        self.q_table[row, col, action] += self.learning_rate * (target_q - current_q)
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_values(self):
        # Value de chaque case = meilleure action possible
        return np.max(self.q_table, axis=2)


# ============================================
# VISUALISATION
# ============================================

def draw_grid(env, agent, episode, total_episodes):
    """Dessiner la grille avec agent et valeurs"""
    plt.clf()  # Effacer
    
    ax = plt.gca()
    ax.set_xlim(0, env.grid_size)
    ax.set_ylim(0, env.grid_size)
    ax.set_aspect('equal')
    ax.set_title(f'Episode {episode}/{total_episodes} | Epsilon: {agent.epsilon:.2f}', 
                 fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    
    # Obtenir les valeurs
    values = agent.get_values()
    
    # Dessiner chaque case
    for i in range(env.grid_size):
        for j in range(env.grid_size):
            # Couleur selon la valeur
            value = values[i, j]
            color = 'white'
            
            if (i, j) == env.goal:
                color = 'green'
            elif (i, j) in env.obstacles:
                color = 'red'
            elif value > 0:
                # Plus c'est proche du but, plus c'est jaune
                intensity = min(value / 100, 1)
                color = (1, 1, 1-intensity)  # Blanc -> Jaune
            
            # Dessiner le carré
            rect = patches.Rectangle((j, i), 1, 1, 
                                     linewidth=2, edgecolor='black', 
                                     facecolor=color, alpha=0.7)
            ax.add_patch(rect)
            
            # Afficher la VALEUR dans la case
            if (i, j) not in env.obstacles:
                ax.text(j + 0.5, i + 0.3, f'{value:.1f}',
                       ha='center', va='center', 
                       fontsize=10, fontweight='bold', color='black')
            
            # Icônes
            if (i, j) == env.goal:
                ax.text(j + 0.5, i + 0.7, '🎯', ha='center', va='center', fontsize=16)
            elif (i, j) in env.obstacles:
                ax.text(j + 0.5, i + 0.5, '🚫', ha='center', va='center', fontsize=16)
    
    # Dessiner l'AGENT (gros point bleu)
    agent_row, agent_col = env.agent_pos
    agent_circle = patches.Circle((agent_col + 0.5, agent_row + 0.5), 
                                  0.35, color='blue', zorder=10, linewidth=2, edgecolor='darkblue')
    ax.add_patch(agent_circle)
    
    plt.draw()
    plt.pause(0.1)  # Pause pour voir l'animation


# ============================================
# ENTRAÎNEMENT AVEC VISUALISATION
# ============================================

def train_with_visualization(total_episodes=40):
    env = GridEnvironment()
    agent = QLearningAgent(env.grid_size)
    
    plt.ion()  # Mode interactif
    fig = plt.figure(figsize=(8, 8))
    
    for episode in range(total_episodes):
        state = env.reset()
        done = False
        steps = 0
        max_steps = 50
        
        while not done and steps < max_steps:
            # Dessiner la grille
            draw_grid(env, agent, episode + 1, total_episodes)
            
            # Choisir action
            action = agent.choose_action(state)
            
            # Faire l'action
            next_state, reward, done = env.step(action)
            
            # Apprendre
            agent.learn(state, action, reward, next_state, done)
            
            state = next_state
            steps += 1
        
        # Dessiner une dernière fois à la fin de l'épisode
        draw_grid(env, agent, episode + 1, total_episodes)
        
        if done:
            if env.agent_pos == env.goal:
                plt.title(f'✅ BUT ATTEINT! | Episode {episode + 1} | But à {env.goal}', 
                         fontsize=14, fontweight='bold', color='green')
            else:
                plt.title(f'💥 OBSTACLE! | Episode {episode + 1} | But à {env.goal}', 
                         fontsize=14, fontweight='bold', color='red')
            plt.pause(0.5)
        
        # Réduire exploration
        agent.decay_epsilon()
        
        # Afficher progrès
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{total_episodes} | "
                  f"Steps: {steps} | Epsilon: {agent.epsilon:.3f}")
    
    plt.ioff()
    plt.show()


# ============================================
# LANCER
# ============================================

print("🤖 APPRENTISSAGE PAR RENFORCEMENT - BUT MOBILE")
print("=" * 50)
print("\nCe que tu vas voir:")
print("- 🤖 Agent (cercle bleu) qui bouge")
print("- 🎯 But (vert) - CHANGE À CHAQUE ÉPISODE!")
print("- 🚫 Obstacles (rouge)")
print("- Les CHIFFRES dans chaque case = VALUE STATE")
print("  (Plus haut = meilleure position)\n")
print("⚠️  Le but change à chaque épisode = plus difficile!")
print("⏳ Démarrage...\n")

train_with_visualization(total_episodes=100)