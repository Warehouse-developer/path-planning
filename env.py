import numpy as np
import gym
from gym import spaces
import pandas as pd
from datetime import datetime

class Task:
    def __init__(self, index, volume, first_time, last_time, priority=0):
        self.index = index
        self.volume = volume
        self.first_time = self.time_to_minutes(first_time)  # 转换为分钟
        self.last_time = self.time_to_minutes(last_time)    # 转换为分钟
        self.priority = priority
        self.assigned_agv = None  # 任务被分配的AGV
        self.is_completed = False
        self.actual_completion_time=100  #实际完工时间
        self.estimated_completion_time =100  #预估完工时间

    @staticmethod
    def time_to_minutes(time_str):
        try:
            if isinstance(time_str, (int, float)):
                return 0
            time_str = str(time_str).strip()
            if time_str == "-" or time_str == "":
                return 0
            h, m = map(int, time_str.split(":"))
            return h * 60 + m
        except (ValueError, AttributeError):
            return 0




class PathPlanner:
    def __init__(self, path_file):
        self.path_data = pd.read_csv(path_file)
        self.path_dict = {}
        for _, row in self.path_data.iterrows():
            key = (int(row["from_node"]), int(row["to_node"]))
            self.path_dict[key] = float(row["distance"]) / 100000

    def calculate_distance(self, from_node, to_node):
        if from_node == to_node:
            return 0
        return self.path_dict.get((from_node, to_node), 0.0)

    def calculate_delay(self, distance):
        base_speed = 1.5  # AGV 速度/s
        traffic_factor = 1 + np.random.uniform(-0.1, 0.1)  # 模拟交通波动
        return distance / (base_speed * traffic_factor)


class SchedulingEnvironment(gym.Env):
    #任务调度
    def __init__(self, task_file, path_file, num_agents):
        super(SchedulingEnvironment, self).__init__()

        tasks_data = pd.read_csv(task_file, sep="\t")
        self.tasks = []
        for idx, row in tasks_data.iterrows():
            self.tasks.append(Task(
                index=int(row["ID"]),  # ID
                volume=float(row["pack_total_volume"]) if row["pack_total_volume"] != '-' else 0.0,  # 体积
                first_time=row["first_receive_tm"],  # 最早接收时间
                last_time=row["last_receive_tm"],  # 最晚接收时间
                priority=0  # 可以根据需求扩展
            ))
        self.original_tasks = [Task(t.index, t.volume, t.first_time, t.last_time, t.priority) for t in
                               self.tasks]

        self.path_planner = PathPlanner(path_file)
        self.num_agents = num_agents
        self.agent_positions = [0] * num_agents
        self.task_completion_time = [0] * len(self.tasks)
        self.action_space = spaces.Discrete(len(self.tasks))
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(len(self.tasks) * 4 + self.num_agents,), dtype=np.float32
        )

    def reset(self):
        self.tasks = [Task(t.index, t.volume, t.first_time, t.last_time, t.priority) for t in self.original_tasks]
        self.agent_positions = [0] * self.num_agents
        self.task_completion_time = [0] * len(self.tasks)
        self.assigned_tasks = [-1] * self.num_agents
        self.current_step =0
        return self.get_state()

    def get_state(self):
        state = []
        # 任务状态信息
        for task in self.tasks:
            state.extend([
                1 if not task.is_completed else 0,  # 任务是否未完成
                task.volume,  # 任务量
                task.priority,  # 任务优先级
                self.path_planner.calculate_distance(0, task.index)  #最短距离
            ])
        # AGV状态信息
        for pos in self.agent_positions:
            state.append(pos)  # AGV 当前位置

        return np.array(state, dtype=np.float32)

    def schedule_tasks(self, agv_id, task_id):
        task = self.tasks[task_id]

        # 计算路径规划的时间
        travel_time = self.path_planner.calculate_delay(
            self.path_planner.calculate_distance(self.agent_positions[agv_id], task.index)
        )

        # 计算预估完工时间
        estimated_completion_time = max(task.first_time, travel_time) + task.volume * 5
        task.estimated_completion_time = estimated_completion_time  # 记录预估完工时间

        # 计算实际完工时间
        start_time = max(self.task_completion_time[task_id], estimated_completion_time)
        actual_completion_time = start_time + task.volume * 5
        task.actual_completion_time = actual_completion_time  # 记录实际完工时间

        # 计算任务调度奖励
        if actual_completion_time > task.last_time:
            scheduling_reward = -20  # 超时惩罚
        else:
            scheduling_reward = 10 + (task.last_time - actual_completion_time) / 10  # 提前完成奖励

        return scheduling_reward, estimated_completion_time, actual_completion_time

    def assign_tasks(self, actions):
        #分配任务给 AGV
        assigned_tasks = {}
        for i, action in enumerate(actions):
            if action < len(self.tasks) and not self.tasks[action].is_completed:
                self.assigned_tasks[i] = action
                assigned_tasks[i] = action
            else:
                self.assigned_tasks[i] = -1
        return assigned_tasks

    def plan_path(self, agv_id, task_id):
        from_node = self.agent_positions[agv_id]
        to_node = self.tasks[task_id].index

        # 计算最短路径和时间
        distance = self.path_planner.calculate_distance(from_node, to_node)
        travel_time = self.path_planner.calculate_delay(distance)

        # 计算路径奖励
        path_reward = - distance * 20 - travel_time * 10  # 惩罚长时间路径

        return path_reward, travel_time

    def decode_action(self, action_index):
        #解码动作
        num_tasks = len(self.tasks)
        agv_id = action_index // num_tasks
        task_id = action_index % num_tasks
        return agv_id, task_id

    def step(self, action):
        """执行一步任务调度和路径规划"""
        rewards = []
        agv_id, task_id = self.decode_action(action)
        if task_id >= len(self.tasks) or self.tasks[task_id].is_completed:
            # 无效动作
            return self.get_state(), -10, False, {}

        # 任务调度
        scheduling_reward, start_time, completion_time = self.schedule_tasks(agv_id, task_id)

        # 计算预估完工时间（使用最短路径和任务体积时间）
        estimated_completion_time = start_time + self.tasks[task_id].volume * 5

        # 记录任务完工时间
        self.tasks[task_id].actual_completion_time = completion_time
        self.tasks[task_id].estimated_completion_time = estimated_completion_time

        # 路径规划
        path_reward, travel_time = self.plan_path(agv_id, task_id)

        # 更新任务状态
        self.tasks[task_id].is_completed = True
        self.task_completion_time[task_id] = completion_time
        self.agent_positions[agv_id] = task_id  # AGV 移动到新位置

        # 计算总奖励
        total_reward = scheduling_reward + path_reward
        rewards.append(total_reward)

        done = self.current_step >= 100

        # 计算指标
        completed_tasks = [t for t in self.tasks if t.is_completed]
        alpha = 0.1
        if not hasattr(self, "exp_success_rate"):
            self.exp_success_rate = len(completed_tasks) / len(self.tasks)  # 初始化
        else:
            self.exp_success_rate = alpha * (len(completed_tasks) / len(self.tasks)) + (
                        1 - alpha) * self.exp_success_rate

        success_rate = self.exp_success_rate
        avg_path_planning_time = np.mean([self.plan_path(0, t.index)[1] for t in completed_tasks])  # 平均路径规划时间
        avg_estimated_completion_time = np.mean([t.estimated_completion_time for t in completed_tasks])  # 预估完工时间
        avg_actual_completion_time = np.mean([t.actual_completion_time for t in completed_tasks])  # 实际完工时间

        info = {
            "task_sequence": [task.index for task in completed_tasks],
            "total_path_length": sum(self.path_planner.calculate_distance(0, task.index) for task in completed_tasks),
            "max_completion_time": max(self.task_completion_time),
            "reward": np.mean(rewards),
            "success_rate": success_rate,
            "avg_path_planning_time": avg_path_planning_time,
            "avg_estimated_completion_time": avg_estimated_completion_time,
            "avg_actual_completion_time": avg_actual_completion_time,
        }

        self.current_step += 1
        return self.get_state(), np.mean(rewards), done, info

    def render(self, mode='human'):
        print(f"Agent Positions: {self.agent_positions}")
        print(f"Remaining Tasks: {sum(1 for task in self.tasks if not task.is_completed)}")


if __name__ == "__main__":
    tasks_file_path = "data/Data/inputnode_0_1101.txt"
    path_file_path = "data/Data/inputdistancetime_0_1101.txt"
    env = SchedulingEnvironment(task_file=tasks_file_path, path_file=path_file_path, num_agents=1)
    obs = env.reset()
    print("初始状态:", obs)
    obs, reward, done, info = env.step(0)
    print("下一步状态:", obs, "奖励:", reward, "是否完成:", done, "信息:", info)
