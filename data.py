import pandas as pd
import numpy as np

np.random.seed(42)

n = 300

data_robot = pd.DataFrame({
    "x_position": np.random.randint(0, 10, n),
    "y_position": np.random.randint(0, 10, n),
    "target_x": np.random.randint(0, 10, n),
    "target_y": np.random.randint(0, 10, n),
    "obstacle_nearby": np.random.choice([0,1], n),
    "step_cost": np.random.randint(-5, 0, n),
    "action": np.random.choice([0,1,2,3], n),
    "reward": np.random.randint(-1, 10, n),
    "done": np.random.choice([0,1], n)
})

data_robot.to_csv("robot_navigation_data.csv", index=False)

print(data_robot.head())