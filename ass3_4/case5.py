import pandas as pd
import numpy as np
data = pd.read_csv(r"D:\OneDrive\Desktop\ml_lab\ass3_4\robot_navigation_data.csv")
Q = np.zeros((10, 4)) 
alpha = 0.7
gamma = 0.9
for i in range(len(data)):
    state = data.loc[i, 'x_position']
    action = data.loc[i, 'action']
    reward = data.loc[i, 'reward']
    next_state = (state + 1) % 10
    Q[state, action] = Q[state, action] + alpha * (
        reward + gamma * np.max(Q[next_state]) - Q[state, action]
    )
print("Q-table trained")
print(Q)
import matplotlib.pyplot as plt
plt.plot(data['reward'].cumsum())
plt.title("Robot Navigation Learning Progress")
plt.xlabel("Steps")
plt.ylabel("Cumulative Reward")
plt.show()