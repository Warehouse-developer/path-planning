import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from env import SchedulingEnvironment
from torch.utils.tensorboard import SummaryWriter
from collections import deque
import random

# 定义 Q 网络结构
class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)  # 输出 Q 值

class DuelingQNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DuelingQNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.value_fc = nn.Linear(64, 1)  # 价值网络
        self.adv_fc = nn.Linear(64, output_dim)  # 优势网络

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        value = self.value_fc(x)
        advantages = self.adv_fc(x)
        return value + (advantages - advantages.mean())  # 返回加权的 Q 值

class D3QN:
    def __init__(self, env, learning_rate=1e-4, gamma=0.99, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995,
                 batch_size=64, target_update_interval=1000, buffer_size=60000, learning_starts=1000):
        self.env = env
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.buffer_size = buffer_size
        self.learning_starts = learning_starts

        # Dueling Q 网络和目标网络
        self.q_network = self._build_dueling_network(env.observation_space.shape[0], env.action_space.n)
        self.target_network = self._build_dueling_network(env.observation_space.shape[0], env.action_space.n)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        self.replay_buffer = deque(maxlen=self.buffer_size)  # 经验回放池
        self.step_count = 0
        self.loss_fn = nn.MSELoss()
        self.writer = SummaryWriter(log_dir=log_dir)

    def _build_dueling_network(self, input_dim, output_dim):
        return DuelingQNetwork(input_dim, output_dim)

    def choose_action(self, state):
        if np.random.rand() <= self.epsilon:
            return self.env.action_space.sample()
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        q_values = self.q_network(state)
        return torch.argmax(q_values, dim=1).item()

    def store_experience(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))

    def sample_batch(self):
        batch = random.sample(self.replay_buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)

    def train(self):
        if len(self.replay_buffer) < self.learning_starts:
            return None

        states, actions, rewards, next_states, dones = self.sample_batch()

        states = torch.tensor(states, dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.tensor(next_states, dtype=torch.float32)
        dones = torch.tensor(dones, dtype=torch.float32)

        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))

        with torch.no_grad():
            next_actions = torch.argmax(self.q_network(next_states), dim=1, keepdim=True)
            next_q_values = self.target_network(next_states).gather(1, next_actions).squeeze(1)
            target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))

        loss = self.loss_fn(current_q_values.squeeze(1), target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def log_metrics(self, complete_time, reward, avg_path_planning_time, avg_estimated_completion_time,
                    avg_actual_completion_time, total_path_length, success_rate, episode):
        self.writer.add_scalar('metrics/avg_reward', reward, episode)
        self.writer.add_scalar('metrics/max_complete_time', complete_time, episode)
        self.writer.add_scalar('metrics/avg_path_planning_time', avg_path_planning_time, episode)
        self.writer.add_scalar('metrics/avg_estimated_completion_time', avg_estimated_completion_time, episode)
        self.writer.add_scalar('metrics/avg_actual_completion_time', avg_actual_completion_time, episode)
        self.writer.add_scalar('metrics/total_path_length', total_path_length, episode)
        self.writer.add_scalar('metrics/success_rate', success_rate, episode)

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


# 自定义回调类
class CustomCallback:
    def __init__(self, total_timesteps=50000):
        self.total_timesteps = total_timesteps
        self.buffer = {
            "max_completion_time": [],
            "reward": [],
            "avg_path_planning_time":[],
            "avg_estimated_completion_time": [],
            "avg_actual_completion_time": [],
            "total_path_length":[],
            "success_rate":[]
        }

    def on_step(self, model, state, action, reward, next_state, done,info,step):
        model.store_experience(state, action, reward, next_state, done)
        loss = model.train()

        self.buffer["reward"].append(reward)
        self.buffer["max_completion_time"].append(info.get("max_completion_time", 0))
        self.buffer["avg_path_planning_time"].append(info.get("avg_path_planning_time", 0))
        self.buffer["avg_estimated_completion_time"].append(info.get("avg_estimated_completion_time", 0))
        self.buffer["avg_actual_completion_time"].append(info.get("avg_actual_completion_time", 0))
        self.buffer["total_path_length"].append(info.get("total_path_length", 0))
        self.buffer["success_rate"].append(info.get("success_rate", 0))
        if done:
            avg_reward = np.mean(self.buffer["reward"])
            avg_delay = np.mean(self.buffer["max_completion_time"])
            avg_path_planning_time = np.mean(self.buffer["max_completion_time"])
            avg_estimated_completion_time = np.mean(self.buffer["avg_estimated_completion_time"])
            avg_actual_completion_time = np.mean(self.buffer["avg_actual_completion_time"])
            total_path_length = np.mean(self.buffer["total_path_length"])
            success_rate = 1-np.mean(self.buffer["success_rate"])
            model.log_metrics(avg_delay, avg_reward,avg_path_planning_time,avg_estimated_completion_time,avg_actual_completion_time,total_path_length,success_rate, step)
            print(f"Reward :{avg_reward}, Max_completion_time :{avg_delay}")
            self.buffer = {key: [] for key in self.buffer}

        return loss


log_dir = "E:/results_path/d3qn"
os.makedirs(log_dir, exist_ok=True)
tasks_file_path = "../data/Data/inputnode_0_1101.txt"
path_file_path = "../data/Data/inputdistancetime_0_1101.txt"

env = SchedulingEnvironment(tasks_file_path, path_file_path, num_agents=3)
model = D3QN(env)

callback = CustomCallback(total_timesteps=60000)


step = 0
for episode in range(60000):
    state = env.reset()
    done = False
    while not done:
        action = model.choose_action(state)
        next_state, reward, done, info = env.step(action)
        loss = callback.on_step(model, state, action, reward, next_state, done,info,step)
        state = next_state
        step+=1
    if episode % model.target_update_interval == 0:
        model.update_target_network()
    model.decay_epsilon()
    if step>=60000 :
        break
