import pandas as pd
import numpy as np
data = pd.read_csv(r"D:\OneDrive\Desktop\ml_lab\ass3_4\self_driving_car_data.csv")
states = data[['speed', 'lane_position', 'distance_front_car',
                'traffic_light', 'obstacle_distance']]
actions = data['action']
rewards = data['reward']
print("State sample:")
print(states.head())
print("Actions sample:")
print(actions.head())
import matplotlib.pyplot as plt
plt.plot(data['reward'])
plt.title("Self Driving Car Rewards Over Time")
plt.xlabel("Steps")
plt.ylabel("Reward")
plt.show()