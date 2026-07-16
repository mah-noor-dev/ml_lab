
# import libraries
import gymnasium as gym
import numpy as np

# create environment
env = gym.make('FrozenLake-v1', is_slippery=False)

# number of states and actions
state_size = env.observation_space.n
action_size = env.action_space.n

# Q-table
q_table = np.zeros((state_size, action_size))

# hyperparameters
learning_rate = 0.8
discount_rate = 0.95

epsilon = 1.0
max_epsilon = 1.0
min_epsilon = 0.01
decay_rate = 0.001

episodes = 10000
max_steps = 100

# store rewards
rewards_all_episodes = []

# training
for episode in range(episodes):

    state = env.reset()
    state = state if isinstance(state, int) else state[0]

    done = False
    total_rewards = 0

    for step in range(max_steps):

        # exploration vs exploitation
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state, :])

        # take action
        new_state, reward, done, info = env.step(action)
        new_state = new_state if isinstance(new_state, int) else new_state[0]

        # update Q-table
        q_table[state, action] = q_table[state, action] + learning_rate * (
            reward + discount_rate * np.max(q_table[new_state, :]) - q_table[state, action]
        )

        state = new_state
        total_rewards += reward

        if done:
            break

    # epsilon decay
    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

    rewards_all_episodes.append(total_rewards)

# ===============================
# PERFORMANCE CHECK
# ===============================

rewards_per_thousand = np.split(np.array(rewards_all_episodes), episodes / 1000)
count = 1000

print("Average rewards per 1000 episodes:\n")

for r in rewards_per_thousand:
    print(count, ":", sum(r / 1000))
    count += 1000


# ===============================
# TEST AGENT
# ===============================

for episode in range(3):

    state = env.reset()
    state = state if isinstance(state, int) else state[0]

    done = False

    print("\nEpisode:", episode + 1)

    for step in range(max_steps):

        action = np.argmax(q_table[state, :])

        new_state, reward, done, info = env.step(action)
        new_state = new_state if isinstance(new_state, int) else new_state[0]

        state = new_state

        env.render()

        if done:
            if reward == 1:
                print("Goal reached")
            else:
                print("Fell in hole")
            break

env.close()