# === RL integration for Phase 2: ITBS + RL ===
# Drop-in file: rl_phase2.py  (or paste into your main script)

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import random
from Phase11 import GlobalSimulator, pd
# -----------------------
# Policy Network (small MLP)
# -----------------------
class PolicyNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PolicyNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Linear(hidden_dim//2, output_dim)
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
        0.0  # reserved for future features (e.g., queue_len)
    ], dtype=np.float32)
    return s


# -----------------------
# Episode rollout (policy acts sequentially on tasks)
# -----------------------
def rollout_episode(policy_net, simulator, sim_time, device_map, epsilon=0.0):
    """
    Returns:
      decisions_dict, log_probs_list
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
        logits = policy_net(state_t)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().flatten()

        # epsilon-greedy exploration optional
        if epsilon > 0.0 and random.random() < epsilon:
            action = random.randrange(len(probs))
            logp = torch.log(torch.tensor(probs[action] + 1e-12))
        else:
            m = torch.distributions.Categorical(logits=logits)
            action = int(m.sample().item())
            logp = m.log_prob(torch.tensor(action))

        # map action: 0 -> local (-1 for simulator), 1..N -> server index (action-1)
        if action == 0:
            decisions[task.task_id] = -1
        else:
            decisions[task.task_id] = action - 1

        log_probs.append(logp)
        probs_record.append(probs)

    return decisions, log_probs, probs_record


# -----------------------
# Reward function (episode-level)
# -----------------------
def compute_episode_reward(results, makespan, sim_time,
                           lambda_off=0.2, lambda_mk=0.01):
    if len(results) == 0:
        return 0.0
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
        results, makespan = simulator.run(decisions)

        reward, avg_qos, offload_ratio, norm_mk = compute_episode_reward(results, makespan, sim_time,
                                                                         lambda_off=lambda_off, lambda_mk=lambda_mk)

        # baseline for variance reduction (running average)
        if running_baseline is None:
            running_baseline = reward
        else:
            running_baseline = 0.9 * running_baseline + 0.1 * reward

        advantage = reward - running_baseline

        # policy gradient loss: - advantage * sum(log_probs)
        loss = - advantage * torch.stack(log_probs).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # decay epsilon
        epsilon = max(eps_end, epsilon * eps_decay)

        if ep % print_every == 0 or ep == 1:
            print(f"[RL] Ep {ep}/{episodes}  reward={reward:.4f}  avgQoS={avg_qos:.4f} offload%={100*offload_ratio:.1f} makespan={makespan:.1f}")

    # save model
    torch.save(policy_net.state_dict(), save_path)
    print(f"[RL] policy saved to {save_path}")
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
    model_path = os.path.join(save_model_dir, f"policy_{s_name.replace(' ','_')}.pt")

    # create or load policy
    policy = PolicyNet(input_dim=7, hidden_dim=128, output_dim=len(edge_srvs) + 1)
    if os.path.exists(model_path):
        try:
            policy.load_state_dict(torch.load(model_path))
            print(f"[RL] Loaded existing model for {s_name}.")
        except Exception as e:
            print("[RL] Failed to load model, training new one.", e)
            policy = train_policy_on_simulator(sim, device_map, sim_time, policy_net=None, episodes=train_episodes, save_path=model_path)
    else:
        policy = train_policy_on_simulator(sim, device_map, sim_time, policy_net=None, episodes=train_episodes, save_path=model_path)

    # evaluate
    raw_res_list, metrics = evaluate_policy(policy, sim, device_map, sim_time, n_runs=3)
    # combine results for plotting compatibilty with your save_and_plot
    combined_raw = pd.concat(raw_res_list, ignore_index=True) if raw_res_list else pd.DataFrame()
    combined_raw["Scenario"] = s_name
    combined_raw["Method"] = "ITBS + RL"

    summary = {
        "Scenario": s_name,
        "Method": "ITBS + RL",
        "Avg_QoS": metrics["Avg_QoS"] if "Avg_QoS" in metrics else 0,
        "System_Makespan": metrics["Makespan"] if "Makespan" in metrics else 0,
        "Schedulability_Rate": (combined_raw["is_schedulable"].sum() / len(combined_raw)) * 100 if not combined_raw.empty else 0,
        "Offload_Ratio": (combined_raw["is_offloaded"].sum() / len(combined_raw)) * 100 if not combined_raw.empty else 0,
        "RawData": combined_raw
    }
    return summary, sim, policy