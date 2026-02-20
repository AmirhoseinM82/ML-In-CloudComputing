import numpy as np
import random
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import heapq
import os
import torch
import torch.nn as nn
import torch.optim as optim

# Visual settings for plots to improve report quality
sns.set_theme(style="whitegrid", palette="muted")



# ==========================================
# Section 1: Class definitions (Models)
# ==========================================

class HardTask:
    def __init__(self, task_id, execution_time, period):
        self.task_id = task_id
        self.execution_time = execution_time
        self.period = period
        self.deadline = period
        self.utilization = execution_time / period


class SoftTask:
    def __init__(self, task_id, arrival_time, execution_time, deadline_relative, origin_device):
        self.task_id = task_id
        self.arrival_time = arrival_time
        self.execution_time = execution_time
        self.deadline_relative = deadline_relative
        self.absolute_deadline = arrival_time + deadline_relative
        self.origin_device = origin_device


class IoTDevice:
    def __init__(self, device_id):
        self.device_id = device_id
        self.hard_tasks = []
        self.soft_tasks_stream = []
        self.u_hard = 0.0
        self.u_server = 0.0
        self.is_hard_schedulable = False
        self.offline_schedule_log = []  # store offline schedule log

    def assign_hard_tasks(self, tasks):
        self.hard_tasks = tasks
        self.u_hard = sum(t.utilization for t in tasks)
        self.u_server = max(0.01, 1.0 - self.u_hard)

        # theoretical check
        theoretical_check = self.u_hard <= 1.0

        # practical check and generate offline schedule (added to ensure feasibility)
        if theoretical_check:
            practical_check, schedule = generate_offline_edf_schedule(self.hard_tasks, sim_window=500)
            self.is_hard_schedulable = practical_check
            self.offline_schedule_log = schedule
        else:
            self.is_hard_schedulable = False

    def assign_soft_tasks(self, tasks):
        self.soft_tasks_stream = tasks


class EdgeServer:
    def __init__(self, server_id, speed_factor):
        self.server_id = server_id
        self.speed_factor = speed_factor


# ==========================================
# Section 2: Data and scenario generators
# ==========================================

def uunifast(n, u_total):
    utilizations = []
    sum_u = u_total
    for i in range(1, n):
        next_sum_u = sum_u * (np.random.random() ** (1.0 / (n - i)))
        utilizations.append(sum_u - next_sum_u)
        sum_u = next_sum_u
    utilizations.append(sum_u)
    return utilizations


def generate_scenario(scenario_name, num_iot, num_edge, hard_tasks_per_iot, simulation_time):
    print(f"--- Generating data for {scenario_name} ---")
    edge_servers = [EdgeServer(f"Edge_{i}", round(random.uniform(1.5, 4.0), 2)) for i in range(num_edge)]
    iot_devices = []

    for i in range(num_iot):
        dev = IoTDevice(f"IoT_{i}")

        valid_hard_tasks = False
        while not valid_hard_tasks:
            target_u = random.uniform(0.4, 0.75)
            u_list = uunifast(hard_tasks_per_iot, target_u)
            hard_tasks = []
            total_u_temp = 0

            for j, u in enumerate(u_list):
                period = random.randint(20, 200)
                c = max(1, int(np.round(period * u)))
                if c >= period:
                    c = period - 1
                task = HardTask(f"{dev.device_id}_H_{j}", c, period)
                hard_tasks.append(task)
                total_u_temp += task.utilization

            # mathematical guarantee + offline simulation guarantee
            if total_u_temp <= 1.0:
                dev.assign_hard_tasks(hard_tasks)
                if dev.is_hard_schedulable:
                    valid_hard_tasks = True

        soft_tasks = []
        curr_time = 0
        mean_interarrival = random.randint(15, 40)
        task_idx = 0
        while curr_time < simulation_time:
            inter_arrival = int(np.random.exponential(mean_interarrival))
            curr_time += max(1, inter_arrival)
            if curr_time > simulation_time:
                break

            exec_time = random.randint(5, 25)
            deadline_rel = exec_time * random.uniform(1.5, 5.0)
            soft_tasks.append(
                SoftTask(f"{dev.device_id}_S_{task_idx}", curr_time, exec_time, deadline_rel, dev.device_id))
            task_idx += 1

        dev.assign_soft_tasks(soft_tasks)
        iot_devices.append(dev)

    return iot_devices, edge_servers


# ==========================================
# Section 3: Exact online system simulator (Global Simulator)
# ==========================================

class GlobalSimulator:
    def __init__(self, iot_devices, edge_servers, sim_time, comm_delay=5):
        self.iot_devices = {d.device_id: d for d in iot_devices}
        self.edge_servers = edge_servers
        self.sim_time = sim_time
        self.comm_delay = comm_delay
        self.all_soft_tasks = []

        index = 0
        for d in iot_devices:
            for t in d.soft_tasks_stream:
                self.all_soft_tasks.append((t, index))
                index += 1

    def run(self, decisions_dict):
        results = []
        local_queues = {d_id: [] for d_id in self.iot_devices.keys()}
        edge_queues = {i: [] for i in range(len(self.edge_servers))}

        for task, _ in self.all_soft_tasks:
            decision = decisions_dict.get(task.task_id, -1)
            if decision == -1:
                local_queues[task.origin_device].append(task)
            else:
                edge_queues[decision].append(task)

        max_soft_finish_time = 0.0

        for d_id, queue in local_queues.items():
            queue.sort(key=lambda x: x.arrival_time)
            dev = self.iot_devices[d_id]
            d_k_prev = 0.0

            for task in queue:
                virtual_start = max(task.arrival_time, d_k_prev)
                virtual_deadline = virtual_start + (task.execution_time / dev.u_server)
                d_k_prev = virtual_deadline

                finish_time = virtual_deadline
                max_soft_finish_time = max(max_soft_finish_time, finish_time)

                tardiness = max(0, finish_time - task.absolute_deadline)
                qos = 1.0 if tardiness <= 0 else max(0.0, 1.0 - (tardiness / task.deadline_relative))

                results.append({
                    "task_id": task.task_id, "device_id": task.origin_device, "decision": "Local (ITBS)",
                    "finish_time": finish_time, "tardiness": tardiness, "qos": qos,
                    "is_schedulable": tardiness <= 0, "is_offloaded": False
                })

        for s_idx, queue in edge_queues.items():
            server = self.edge_servers[s_idx]
            for t in queue:
                t.edge_arrival = t.arrival_time + self.comm_delay

            queue.sort(key=lambda x: x.edge_arrival)
            time_cursor = 0.0
            ready_queue = []
            task_idx = 0

            while task_idx < len(queue) or ready_queue:
                while task_idx < len(queue) and queue[task_idx].edge_arrival <= time_cursor:
                    heapq.heappush(ready_queue,
                                   (queue[task_idx].absolute_deadline, id(queue[task_idx]), queue[task_idx]))
                    task_idx += 1

                if not ready_queue:
                    time_cursor = queue[task_idx].edge_arrival
                    continue

                _, _, current_task = heapq.heappop(ready_queue)
                exec_duration = current_task.execution_time / server.speed_factor
                finish_at_edge = time_cursor + exec_duration
                finish_time = finish_at_edge + self.comm_delay

                time_cursor = finish_at_edge
                max_soft_finish_time = max(max_soft_finish_time, finish_time)

                tardiness = max(0, finish_time - current_task.absolute_deadline)
                qos = 1.0 if tardiness <= 0 else max(0.0, 1.0 - (tardiness / current_task.deadline_relative))

                results.append({
                    "task_id": current_task.task_id, "device_id": current_task.origin_device,
                    "decision": f"Edge_{s_idx}",
                    "finish_time": finish_time, "tardiness": tardiness, "qos": qos,
                    "is_schedulable": tardiness <= 0, "is_offloaded": True
                })

        system_makespan = max_soft_finish_time
        return results, system_makespan


# ==========================================
# Section 4: Baseline algorithms
# ==========================================

def run_baseline_itbs(simulator):
    decisions = {task.task_id: -1 for task, _ in simulator.all_soft_tasks}
    return simulator.run(decisions)


def run_baseline_ga(simulator, pop_size=20, generations=10):
    tasks_list = simulator.all_soft_tasks
    num_genes = len(tasks_list)
    if num_genes == 0:
        return [], 0
    num_servers = len(simulator.edge_servers)
    gene_options = [-1] + list(range(num_servers))

    population = [[random.choice(gene_options) for _ in range(num_genes)] for _ in range(pop_size)]

    def evaluate(chrom):
        decisions = {tasks_list[i][0].task_id: chrom[i] for i in range(num_genes)}
        results, _ = simulator.run(decisions)
        return sum(r['qos'] for r in results) / num_genes

    for gen in range(generations):
        fitness_scores = [evaluate(chrom) for chrom in population]
        best_idx = np.argmax(fitness_scores)
        new_population = [population[best_idx].copy()]

        def tournament_selection():
            participants = random.sample(list(range(pop_size)), 3)
            best = max(participants, key=lambda idx: fitness_scores[idx])
            return population[best]

        while len(new_population) < pop_size:
            p1 = tournament_selection()
            p2 = tournament_selection()
            cut = random.randint(1, num_genes - 1)
            child = p1[:cut] + p2[cut:]
            for i in range(num_genes):
                if random.random() < 0.05:
                    child[i] = random.choice(gene_options)
            new_population.append(child)
        population = new_population

    fitness_scores = [evaluate(chrom) for chrom in population]
    best_idx = np.argmax(fitness_scores)
    best_chrom = population[best_idx]
    final_decisions = {tasks_list[i][0].task_id: best_chrom[i] for i in range(num_genes)}

    return simulator.run(final_decisions)


# ==========================================
# Section 5: Produce outputs (tables and logs)
# ==========================================

def export_tasks_and_schedules(iot_devices_map):
    all_tasks_data = []

    # Extract offline schedule log only for one sample device (to avoid large files)
    # You can reference this file in the project report.
    sample_device_schedule = None
    sample_device_name = ""

    for scenario_name, iot_devices in iot_devices_map.items():
        for dev in iot_devices:
            if sample_device_schedule is None and len(dev.offline_schedule_log) > 0:
                sample_device_schedule = dev.offline_schedule_log
                sample_device_name = dev.device_id

            for h_task in dev.hard_tasks:
                all_tasks_data.append({
                    "Scenario": scenario_name, "Device_ID": dev.device_id, "Task_Type": "Hard Periodic",
                    "Task_ID": h_task.task_id, "Arrival_Time": "-", "Execution_Time": h_task.execution_time,
                    "Deadline": h_task.deadline, "Period": h_task.period, "Utilization": round(h_task.utilization, 3)
                })

            for s_task in dev.soft_tasks_stream:
                all_tasks_data.append({
                    "Scenario": scenario_name, "Device_ID": dev.device_id, "Task_Type": "Soft Aperiodic",
                    "Task_ID": s_task.task_id, "Arrival_Time": s_task.arrival_time,
                    "Execution_Time": s_task.execution_time,
                    "Deadline": s_task.absolute_deadline, "Period": "-", "Utilization": "-"
                })

    # Save tasks specification table
    pd.DataFrame(all_tasks_data).to_csv("Tasks_Specifications.csv", index=False, encoding='utf-8-sig')
    print("✅ Tasks specification table saved.")

    # Save a sample offline schedule log
    if sample_device_schedule:
        pd.DataFrame(sample_device_schedule).to_csv(f"Offline_Schedule_Sample_{sample_device_name}.csv", index=False)
        print(f"✅ Offline schedule proof log for {sample_device_name} has been generated.")


# ==========================================
# Section 6: Analysis and plotting
# ==========================================

def save_and_plot(all_results, all_iot_devices_map):
    df = pd.DataFrame(all_results)

    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="Avg_QoS", hue="Method", data=df, palette="viridis")
    plt.title("System Average Quality of Service (QoS) across Scenarios")
    plt.ylabel("Average QoS (0.0 to 1.0)")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("1_System_Avg_QoS.png", dpi=300)
    plt.close()

    # Safe QoS distribution plot (keep your robust version from earlier if you used it)
    plt.figure(figsize=(10, 6))
    raw_df = pd.concat([item["RawData"] for item in all_results], ignore_index=True)
    sns.boxplot(x="Scenario", y="qos", hue="Method", data=raw_df, palette="Set2")
    plt.title("Task Quality of Service Distribution")
    plt.ylabel("Task QoS")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("2_Tasks_QoS_Distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="System_Makespan", hue="Method", data=df, palette="magma")
    plt.title("System Makespan (Time to Complete All Tasks)")
    plt.ylabel("Makespan (Time Units)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("3_System_Makespan.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="Schedulability_Rate", hue="Method", data=df, palette="Blues")
    plt.title("Soft Tasks Schedulability Rate (%)")
    plt.ylabel("Schedulability (%)")
    plt.ylim(0, 105)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("4_Soft_Schedulability.png", dpi=300)
    plt.close()

    # ---------------------------
    # Plot 5: Offload Ratio across Scenarios for ALL methods
    # ---------------------------
    # We keep Offload_Ratio as the plotted metric and compare methods using hue
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="Offload_Ratio", hue="Method", data=df, palette="Paired")
    plt.title("Offload Ratio (%) by Scenario and Method")
    plt.ylabel("Offload Ratio (%)")
    plt.ylim(0, 100)
    plt.xticks(rotation=15)
    plt.legend(title="Method", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("5_Offload_Ratio_By_Method.png", dpi=300)
    plt.close()

    # ---------------------------
    # Plot 6: Hard Tasks Offline Schedulability shown per Method for consistent layout
    # ---------------------------
    # Hard schedulability is intrinsic to the IoT devices (offline EDF proof). To make the plot layout
    # consistent with the other plots (Scenario x Method), we repeat the scenario-level hard-rate for each method.
    hard_data = []
    for scenario_name, iot_list in all_iot_devices_map.items():
        rate = sum(1 for d in iot_list if d.is_hard_schedulable) / len(iot_list) * 100
        hard_data.append({"Scenario": scenario_name, "Hard_Schedulability": rate})

    df_hard = pd.DataFrame(hard_data)

    # replicate per method so plotting with hue aligns with other plots
    methods = df["Method"].unique().tolist()
    if len(methods) == 0:
        methods = ["Base 2: Pure ITBS", "Base 1: GA", "ITBS + RL"]

    rows = []
    for _, row in df_hard.iterrows():
        for m in methods:
            rows.append({"Scenario": row["Scenario"], "Method": m, "Hard_Schedulability": row["Hard_Schedulability"]})
    df_hard_long = pd.DataFrame(rows)

    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="Hard_Schedulability", hue="Method", data=df_hard_long, palette="Greens")
    plt.title("Hard Tasks Offline Schedulability Rate (%) by Scenario and Method")
    plt.ylabel("Hard Tasks Schedulability (%)")
    plt.ylim(0, 110)
    plt.xticks(rotation=15)
    plt.legend(title="Method", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("6_Hard_Schedulability_By_Method.png", dpi=300)
    plt.close()

    print("✅ All plots have been generated successfully.")

# -----------------------
# Policy Network (small MLP)
# -----------------------
class PolicyNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PolicyNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        logits = self.net(x)
        return logits  # we'll apply softmax outside when sampling


# -----------------------
# Helper: build state vector for a soft task
# -----------------------
def build_task_state(task, device_obj, edge_servers, sim_time):
    # simple normalization; adjust if you change ranges
    max_exec = 50.0
    max_dead_mult = 200.0
    max_arrival = sim_time
    avg_edge_speed = np.mean([s.speed_factor for s in edge_servers]) if edge_servers else 1.0

    s = np.array([
        min(task.execution_time / max_exec, 1.0),
        min(task.deadline_relative / max_dead_mult, 1.0),
        min(task.arrival_time / max_arrival, 1.0),
        min(device_obj.u_hard, 1.0),
        min(device_obj.u_server, 1.0),
        min(avg_edge_speed / 5.0, 1.0),  # assume speeds up to ~5
        0.0  # reserved for future features (e.g., queue length)
    ], dtype=np.float32)
    return s


# -----------------------
# Episode rollout (policy acts sequentially on tasks)
# -----------------------
def rollout_episode(policy_net, simulator, sim_time, device_map, epsilon=0.0):
    """
    Returns:
      decisions_dict, log_probs_list, probs_record
    """
    tasks_list = simulator.all_soft_tasks  # list of (SoftTask, idx)
    decisions = {}
    log_probs = []
    probs_record = []

    input_dim = 7
    for (task, _) in tasks_list:
        dev = device_map[task.origin_device]
        state_vec = build_task_state(task, dev, simulator.edge_servers, sim_time)
        state_t = torch.from_numpy(state_vec).unsqueeze(0)  # shape [1, input_dim]
        logits = policy_net(state_t)  # shape [1, num_actions]

        # create distribution (batch of size 1)
        m = torch.distributions.Categorical(logits=logits)

        # get probabilities for potential logging (numpy)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().flatten()
        probs_record.append(probs)

        # choose action (epsilon-greedy)
        num_actions = logits.shape[-1]
        if epsilon > 0.0 and random.random() < epsilon:
            action = random.randrange(num_actions)
        else:
            # sample from the policy distribution
            action = int(m.sample().item())

        # compute log prob ALWAYS from the distribution, using a 1-D tensor for shape stability
        action_tensor = torch.tensor([action], dtype=torch.long, device=logits.device)
        logp = m.log_prob(action_tensor)  # returns shape [1]
        logp = logp.squeeze()  # make it a 0-D tensor (scalar), consistent

        # map action: 0 -> local (-1 for simulator), 1..N -> server index (action-1)
        if action == 0:
            decisions[task.task_id] = -1
        else:
            decisions[task.task_id] = action - 1

        log_probs.append(logp)

    return decisions, log_probs, probs_record


# -----------------------
# Reward function (episode-level)
# -----------------------
def compute_episode_reward(results, makespan, sim_time,
                           lambda_off=0.2, lambda_mk=0.01):
    if len(results) == 0:
        return 0.0, 0.0, 0.0, 0.0
    avg_qos = np.mean([r['qos'] for r in results])
    offload_ratio = np.mean([1.0 if r['is_offloaded'] else 0.0 for r in results])
    norm_mk = makespan / float(sim_time)
    reward = avg_qos - lambda_off * offload_ratio - lambda_mk * norm_mk
    return reward, avg_qos, offload_ratio, norm_mk


# -----------------------
# Training loop (REINFORCE)
# -----------------------
def train_policy_on_simulator(simulator, device_map, sim_time,
                              policy_net=None,
                              episodes=300, batch_size=8,
                              gamma=0.99, lr=1e-3,
                              save_path="rl_policy.pt",
                              print_every=20,
                              lambda_off=0.2, lambda_mk=0.01,
                              eps_start=0.2, eps_end=0.0, eps_decay=0.995):
    num_actions = len(simulator.edge_servers) + 1
    input_dim = 7
    if policy_net is None:
        policy_net = PolicyNet(input_dim=input_dim, hidden_dim=128, output_dim=num_actions)

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    running_baseline = None
    epsilon = eps_start

    for ep in range(1, episodes + 1):
        # rollout
        decisions, log_probs, _ = rollout_episode(policy_net, simulator, sim_time, device_map, epsilon=epsilon)

        # If there were no soft tasks, skip update
        if len(log_probs) == 0:
            # still decay epsilon and optionally print
            epsilon = max(eps_end, epsilon * eps_decay)
            if ep % print_every == 0 or ep == 1:
                print(f"[RL] Ep {ep}/{episodes}  skipped (no soft tasks).")
            continue

        # run simulator with decisions
        results, makespan = simulator.run(decisions)

        reward, avg_qos, offload_ratio, norm_mk = compute_episode_reward(results, makespan, sim_time,
                                                                         lambda_off=lambda_off, lambda_mk=lambda_mk)

        # running baseline for variance reduction (exponential moving average)
        if running_baseline is None:
            running_baseline = reward
        else:
            running_baseline = 0.9 * running_baseline + 0.1 * reward

        advantage = reward - running_baseline

        # Ensure we have a tensor of log_probs stacked (each is 0-D tensor) and compute loss
        log_prob_tensor = torch.stack([lp for lp in log_probs])  # shape [N]
        loss = - advantage * log_prob_tensor.sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # decay epsilon
        epsilon = max(eps_end, epsilon * eps_decay)

        if ep % print_every == 0 or ep == 1:
            print(f"[RL] Ep {ep}/{episodes}  reward={reward:.4f}  avgQoS={avg_qos:.4f} offload%={100*offload_ratio:.1f} makespan={makespan:.1f}")

    # save model
    torch.save(policy_net.state_dict(), save_path)
    print(f"[RL] Policy saved to {save_path}")
    return policy_net


# -----------------------
# Evaluate trained policy (single eval)
# -----------------------
def evaluate_policy(policy_net, simulator, device_map, sim_time, n_runs=5):
    all_results = []
    all_metrics = []
    for r in range(n_runs):
        decisions, _, _ = rollout_episode(policy_net, simulator, sim_time, device_map, epsilon=0.0)
        results, makespan = simulator.run(decisions)
        reward, avg_qos, offload_ratio, norm_mk = compute_episode_reward(results, makespan, sim_time)
        all_results.append(pd.DataFrame(results))
        all_metrics.append({
            "Avg_QoS": avg_qos,
            "Offload_Ratio": offload_ratio * 100.0,
            "Makespan": makespan,
            "Reward": reward,
            "NumTasks": len(results)
        })
    df_metrics = pd.DataFrame(all_metrics)
    return all_results, df_metrics.mean().to_dict()


# -----------------------
# Integration helper: for a scenario, train & evaluate & return summary
# -----------------------
def run_rl_for_scenario(s_name, iot_devs, edge_srvs, sim_time,
                        train_episodes=200, save_model_dir="models_rl"):
    os.makedirs(save_model_dir, exist_ok=True)
    sim = GlobalSimulator(iot_devs, edge_srvs, sim_time)
    device_map = {d.device_id: d for d in iot_devs}
    model_path = os.path.join(save_model_dir, f"policy_{s_name.replace(' ', '_')}.pt")

    # create or load policy
    policy = PolicyNet(input_dim=7, hidden_dim=128, output_dim=len(edge_srvs) + 1)
    if os.path.exists(model_path):
        try:
            policy.load_state_dict(torch.load(model_path))
            print(f"[RL] Loaded existing model for {s_name}.")
        except Exception as e:
            print("[RL] Failed to load model, training a new one:", e)
            policy = train_policy_on_simulator(sim, device_map, sim_time, policy_net=None, episodes=train_episodes, save_path=model_path)
    else:
        policy = train_policy_on_simulator(sim, device_map, sim_time, policy_net=None, episodes=train_episodes, save_path=model_path)

    # evaluate
    raw_res_list, metrics = evaluate_policy(policy, sim, device_map, sim_time, n_runs=3)
    # combine results for plotting compatibility with save_and_plot
    combined_raw = pd.concat(raw_res_list, ignore_index=True) if raw_res_list else pd.DataFrame()
    combined_raw["Scenario"] = s_name
    combined_raw["Method"] = "ITBS + RL"

    summary = {
        "Scenario": s_name,
        "Method": "ITBS + RL",
        "Avg_QoS": metrics.get("Avg_QoS", 0),
        "System_Makespan": metrics.get("Makespan", 0),
        "Schedulability_Rate": (combined_raw["is_schedulable"].sum() / len(combined_raw)) * 100 if not combined_raw.empty else 0,
        "Offload_Ratio": (combined_raw["is_offloaded"].sum() / len(combined_raw)) * 100 if not combined_raw.empty else 0,
        "RawData": combined_raw
    }
    return summary, sim, policy


# ==========================================
# New section: Offline EDF simulator for hard periodic tasks
# ==========================================
def generate_offline_edf_schedule(hard_tasks, sim_window=500):
    """
    This function is a tick-by-tick simulator for a preemptive EDF scheduler.
    It simulates hard periodic tasks over a time window and guarantees no deadlines are missed.
    The output of this function serves as the "provided offline schedule" required by the project.
    """
    schedule_log = []
    ready_queue = []
    next_arrival = {t.task_id: 0 for t in hard_tasks}
    job_counters = {t.task_id: 1 for t in hard_tasks}

    for current_time in range(sim_window):
        # 1. Check arrival of new job instances from periodic tasks
        for t in hard_tasks:
            if current_time == next_arrival[t.task_id]:
                abs_deadline = current_time + t.period
                ready_queue.append({
                    'task_id': t.task_id,
                    'rem_time': t.execution_time,
                    'abs_deadline': abs_deadline,
                    'job_id': f"J{job_counters[t.task_id]}"
                })
                next_arrival[t.task_id] += t.period
                job_counters[t.task_id] += 1

        # 2. Check for missed deadlines (Deadline Miss)
        for job in ready_queue:
            if current_time >= job['abs_deadline'] and job['rem_time'] > 0:
                # If a deadline is missed (shouldn't happen if U <= 1 and tasks are properly generated)
                return False, []

        # 3. Select job based on EDF (earliest absolute deadline)
        if ready_queue:
            # sort by absolute deadline
            ready_queue.sort(key=lambda x: x['abs_deadline'])
            executing_job = ready_queue[0]

            schedule_log.append({
                'Time': current_time,
                'Task_ID': executing_job['task_id'],
                'Job_ID': executing_job['job_id'],
                'Remaining_C': executing_job['rem_time'] - 1,
                'Abs_Deadline': executing_job['abs_deadline']
            })

            executing_job['rem_time'] -= 1

            # remove from queue when finished
            if executing_job['rem_time'] == 0:
                ready_queue.pop(0)
        else:
            schedule_log.append({
                'Time': current_time,
                'Task_ID': 'IDLE',
                'Job_ID': '-',
                'Remaining_C': 0,
                'Abs_Deadline': '-'
            })

    return True, schedule_log

# ==========================================
# Main Execution
# ==========================================

if __name__ == "__main__":
    SIMULATION_TIME = 2000
    summary_results = []
    iot_devices_map = {}

    scenarios_to_run = [
        {"name": "Scen_A_30IoT_5Edge", "iot": 30, "edge": 5},
        {"name": "Scen_B_100IoT_1Edge", "iot": 100, "edge": 1},
        {"name": "Scen_C_100IoT_5Edge", "iot": 100, "edge": 5},
        {"name": "Scen_D_100IoT_10Edge", "iot": 100, "edge": 10}
    ]

    for sc in scenarios_to_run:
        s_name = sc["name"]
        print(f"\n--- Generating scenario: {s_name} ---")

        iot_devs, edge_srvs = generate_scenario(
            s_name,
            num_iot=sc["iot"],
            num_edge=sc["edge"],
            hard_tasks_per_iot=20,
            simulation_time=SIMULATION_TIME
        )

        iot_devices_map[s_name] = iot_devs

        # Create a single simulator instance for baseline evaluations
        sim = GlobalSimulator(iot_devs, edge_srvs, SIMULATION_TIME)

        # --- Baseline 2: Pure ITBS ---
        print(f"[{s_name}] Running Baseline 2 (Pure ITBS)...")
        res_itbs, makespan_itbs = run_baseline_itbs(sim)

        # --- Baseline 1: Genetic Algorithm ---
        print(f"[{s_name}] Running Baseline 1 (Genetic Algorithm)...")
        res_ga, makespan_ga = run_baseline_ga(sim, pop_size=20, generations=10)

        # Add baseline results to summary_results (including raw task-level data)
        for method_name, raw_res, sys_mk in [
            ("Base 2: Pure ITBS", res_itbs, makespan_itbs),
            ("Base 1: GA", res_ga, makespan_ga)
        ]:
            df_raw = pd.DataFrame(raw_res)
            df_raw["Scenario"] = s_name
            df_raw["Method"] = method_name

            summary_results.append({
                "Scenario": s_name,
                "Method": method_name,
                "Avg_QoS": df_raw["qos"].mean() if not df_raw.empty else 0,
                "System_Makespan": sys_mk,
                "Schedulability_Rate": (
                    (df_raw["is_schedulable"].sum() / len(df_raw)) * 100
                    if not df_raw.empty else 0
                ),
                "Offload_Ratio": (
                    (df_raw["is_offloaded"].sum() / len(df_raw)) * 100
                    if not df_raw.empty else 0
                ),
                "RawData": df_raw
            })

        # --- Phase 2: ITBS + Reinforcement Learning ---
        print(f"[{s_name}] Training and evaluating ITBS + RL...")
        summary_rl, sim_obj, policy = run_rl_for_scenario(
            s_name,
            iot_devs,
            edge_srvs,
            SIMULATION_TIME,
            train_episodes=250
        )

        # Ensure RawData contains Scenario and Method columns
        if "RawData" in summary_rl and not summary_rl["RawData"].empty:
            summary_rl["RawData"]["Scenario"] = s_name
            summary_rl["RawData"]["Method"] = "ITBS + RL"

        summary_results.append(summary_rl)

    # Save result tables and generate plots
    print("\n--- Generating output files and plots ---")
    export_tasks_and_schedules(iot_devices_map)
    save_and_plot(summary_results, iot_devices_map)

    # Print final evaluation summary
    print("\n--- Summary of Evaluation Metrics ---")
    df_summary = pd.DataFrame(summary_results).drop(columns=["RawData"])
    print(df_summary.to_string(index=False))