import numpy as np
import random
import json
import heapq
import matplotlib.pyplot as plt
import copy
import pandas as pd
import seaborn as sns
from math import gcd  # برای LCM (اختیاری، اما استفاده نشد)

# تنظیمات نمایش نمودارها
sns.set(style="whitegrid")


# ==========================================
# بخش ۱: تعاریف کلاس‌ها (Models)
# ==========================================

class HardTask:
    def __init__(self, task_id, execution_time, period, deadline):
        self.task_id = task_id
        self.execution_time = execution_time
        self.period = period
        self.deadline = deadline
        self.utilization = execution_time / period

    def to_dict(self):
        return {"id": self.task_id, "C": self.execution_time, "T": self.period, "D": self.deadline,
                "U": self.utilization}


class SoftTask:
    def __init__(self, task_id, arrival_time, execution_time, deadline_relative, origin_device):
        self.task_id = task_id
        self.arrival_time = arrival_time
        self.execution_time = execution_time
        self.deadline_relative = deadline_relative
        self.absolute_deadline = arrival_time + deadline_relative
        self.origin_device = origin_device  # برای ردیابی در شبیه‌سازی گلوبال

    def to_dict(self):
        return {
            "id": self.task_id, "r": self.arrival_time, "C": self.execution_time,
            "rel_D": self.deadline_relative, "abs_D": self.absolute_deadline,
            "origin": self.origin_device
        }


class IoTDevice:
    def __init__(self, device_id):
        self.device_id = device_id
        self.hard_tasks = []
        self.soft_tasks_stream = []
        self.u_hard = 0.0
        self.u_server = 0.0
        self.is_hard_schedulable = False  # جدید: وضعیت schedulability

    def assign_hard_tasks(self, tasks):
        self.hard_tasks = tasks
        self.u_hard = sum(t.execution_time / t.period for t in tasks)
        # تخصیص پهنای باند باقی‌مانده به سرور ITBS
        self.u_server = max(0.01, 1.0 - self.u_hard)
        # چک schedulability بعد از assign (در generate صدا زده می‌شود)
        self.is_hard_schedulable = False

    def assign_soft_tasks(self, tasks):
        self.soft_tasks_stream = tasks

    def to_dict(self):
        return {
            "device_id": self.device_id,
            "u_hard": self.u_hard,
            "u_server": self.u_server,
            "is_hard_schedulable": self.is_hard_schedulable,
            "hard_tasks": [t.to_dict() for t in self.hard_tasks],
            "soft_tasks": [t.to_dict() for t in self.soft_tasks_stream]
        }


class EdgeServer:
    def __init__(self, server_id, speed_factor):
        self.server_id = server_id
        self.speed_factor = speed_factor

    def to_dict(self):
        return {"server_id": self.server_id, "speed_factor": self.speed_factor}


# ==========================================
# بخش ۲: توابع تولید داده (Generators)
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


def edf_simulator(device, sim_time=5000):  # بهبودیافته: سریع‌تر + makespan
    """
    شبیه‌سازی EDF بهبودیافته برای وظایف سخت.
    - چک miss داخل حلقه (قبل از اجرا).
    - exec_amount = remaining (سریع‌تر).
    - بازگشت: (schedulable: bool, makespan: float)
    """
    instances = []
    for task in device.hard_tasks:
        release = 0
        while release < sim_time:
            abs_deadline = release + task.deadline
            instances.append([release, abs_deadline, task.execution_time, task.task_id])
            release += task.period

    if not instances:
        return True, 0.0

    instances.sort(key=lambda x: x[0])

    ready_queue = []  # (deadline, task_id, remaining)
    current_time = 0.0
    next_release_idx = 0

    while next_release_idx < len(instances) or ready_queue:
        # اضافه کردن released instances
        while next_release_idx < len(instances) and instances[next_release_idx][0] <= current_time:
            inst = instances[next_release_idx]
            heapq.heappush(ready_queue, (inst[1], inst[3], inst[2]))
            next_release_idx += 1

        if not ready_queue:
            if next_release_idx < len(instances):
                current_time = instances[next_release_idx][0]
            continue

        # earliest deadline
        deadline, task_id, remaining = heapq.heappop(ready_queue)

        # چک miss قبل از اجرا
        if current_time >= deadline:
            return False, current_time  # miss

        # اجرا کل remaining (سریع‌تر)
        exec_amount = remaining
        current_time += exec_amount
        remaining -= exec_amount

        if remaining > 0:
            heapq.heappush(ready_queue, (deadline, task_id, remaining))

    return True, current_time  # schedulable + makespan


def check_edf_schedulable(device, max_retries=10):
    """
    چک schedulability + محاسبه makespan_hard.
    """
    for retry in range(max_retries):
        schedulable, makespan = edf_simulator(device)
        if schedulable:
            device.is_hard_schedulable = True
            device.makespan_hard = makespan
            return True
        else:
            # regenerate با u کمتر
            target_u = max(0.4, device.u_hard * 0.9)
            u_list = uunifast(len(device.hard_tasks), target_u)
            hard_tasks = []
            for j, u in enumerate(u_list):
                period = random.randint(20, 200)
                c = max(1, int(np.round(period * u)))
                if c >= period: c = period - 1
                hard_tasks.append(HardTask(f"{device.device_id}_H_{j}", c, period, period))
            device.hard_tasks = hard_tasks
            device.u_hard = sum(t.execution_time / t.period for t in hard_tasks)
            device.u_server = max(0.01, 1.0 - device.u_hard)
    device.is_hard_schedulable = False
    device.makespan_hard = 0.0
    print(f"Warning: Device {device.device_id} not schedulable after retries.")
    return False


def generate_scenario(scenario_name, num_iot, num_edge, hard_tasks_per_iot, simulation_time):
    print(f"--- Generating {scenario_name} ---")

    # 1. ایجاد سرورهای لبه
    edge_servers = []
    for i in range(num_edge):
        speed = round(random.uniform(1.5, 4.0), 2)
        edge_servers.append(EdgeServer(f"Edge_{i}", speed))

    # 2. ایجاد دستگاه‌های IoT و وظایف
    iot_devices = []
    schedulable_count = 0
    for i in range(num_iot):
        dev = IoTDevice(f"IoT_{i}")

        # الف) وظایف سخت (Hard) — با چک EDF
        target_u = random.uniform(0.5, 0.7)
        u_list = uunifast(hard_tasks_per_iot, target_u)
        hard_tasks = []
        for j, u in enumerate(u_list):
            period = random.randint(20, 200)
            c = max(1, int(np.round(period * u)))
            if c >= period: c = period - 1
            hard_tasks.append(HardTask(f"{dev.device_id}_H_{j}", c, period, period))
        dev.assign_hard_tasks(hard_tasks)

        # چک و تضمین schedulability
        if check_edf_schedulable(dev):
            schedulable_count += 1

        # ب) وظایف نرم (Soft)
        soft_tasks = []
        curr_time = 0
        mean_interarrival = 25  # میانگین نرخ ورود
        task_idx = 0
        while curr_time < simulation_time:
            inter_arrival = int(np.random.exponential(mean_interarrival))
            curr_time += max(1, inter_arrival)
            if curr_time > simulation_time: break

            exec_time = random.randint(5, 20)
            deadline_rel = exec_time * random.randint(2, 6)  # Soft deadline loose enough
            soft_tasks.append(
                SoftTask(f"{dev.device_id}_S_{task_idx}", curr_time, exec_time, deadline_rel, dev.device_id))
            task_idx += 1

        dev.assign_soft_tasks(soft_tasks)
        iot_devices.append(dev)

    print(f"Schedulable Hard Tasks: {schedulable_count}/{num_iot} devices")
    return iot_devices, edge_servers


# ==========================================
# بخش ۳: شبیه‌ساز دقیق سیستم (Global Simulator)
# ==========================================

class GlobalSimulator:
    """
    این کلاس کل محیط را شبیه‌سازی می‌کند. تمام وظایف از تمام دستگاه‌ها را جمع‌آوری کرده
    و بر اساس تصمیمات (Decision Vector) زمان‌بندی می‌کند. این کار برای محاسبه دقیق
    زمان انتظار در صف سرورهای لبه (Edge Contention) ضروری است.
    """

    def __init__(self, iot_devices, edge_servers, comm_delay=5):
        self.iot_devices = {d.device_id: d for d in iot_devices}
        self.edge_servers = edge_servers
        self.comm_delay = comm_delay

        # جمع‌آوری تمام وظایف نرم
        self.all_soft_tasks = []
        self.task_map = {}  # نقشه برای دسترسی سریع به وظیفه
        index = 0
        for d in iot_devices:
            for t in d.soft_tasks_stream:
                # اضافه کردن ایندکس برای نگاشت به بردار تصمیم
                self.all_soft_tasks.append((t, index))
                self.task_map[t.task_id] = t
                index += 1

        # مرتب‌سازی وظایف بر اساس زمان ورود (برای شبیه‌سازی واقعی)
        self.all_soft_tasks.sort(key=lambda x: x[0].arrival_time)

    def run(self, decisions_dict):
        """
        decisions_dict: دیکشنری که کلید آن task_id و مقدار آن تصمیم است.
        -1: Local (ITBS)
        0..M: Edge Server Index
        """
        results = []

        # وضعیت سرورهای لبه: زمان آزاد شدن هر سرور
        edge_free_time = {i: 0.0 for i in range(len(self.edge_servers))}

        # وضعیت ITBS برای هر دستگاه IoT (Virtual Deadline)
        # نکته: در شبیه‌سازی دقیق، ما باید زمان واقعی را هم ردیابی کنیم اما برای تقریب خوب:
        # ITBS Deadline = max(arrival, d_prev) + C/Us
        # Finish Time Local ~= ITBS Deadline (با فرض اینکه U_hard + U_server <= 1 و سیستم پایدار است)
        # این تقریب برای محاسبه Tardiness وظایف نرم قابل قبول است.
        iot_itbs_deadline = {d_id: 0.0 for d_id in self.iot_devices.keys()}

        # شمارنده برای آمار
        schedulable_count = 0
        total_tasks = 0

        for task, original_idx in self.all_soft_tasks:
            decision = decisions_dict.get(task.task_id, -1)
            total_tasks += 1

            start_time = 0
            finish_time = 0
            is_offloaded = False

            if decision == -1:  # LOCAL (ITBS)
                dev = self.iot_devices[task.origin_device]
                # محاسبه ITBS Deadline
                r_k = task.arrival_time
                d_prev = iot_itbs_deadline[task.origin_device]

                # فرمول ITBS
                virtual_start = max(r_k, d_prev)
                virtual_finish = virtual_start + (task.execution_time / dev.u_server)

                iot_itbs_deadline[task.origin_device] = virtual_finish
                finish_time = virtual_finish  # تقریب زمان پایان

            else:  # OFFLOAD (Edge)
                is_offloaded = True
                server_idx = decision
                server = self.edge_servers[server_idx]

                arrival_at_edge = task.arrival_time + self.comm_delay
                start_exec = max(arrival_at_edge, edge_free_time[server_idx])
                exec_duration = task.execution_time / server.speed_factor
                finish_at_edge = start_exec + exec_duration

                # به‌روزرسانی زمان آزاد سرور
                edge_free_time[server_idx] = finish_at_edge

                finish_time = finish_at_edge + self.comm_delay

            # محاسبه معیارها
            tardiness = max(0, finish_time - task.absolute_deadline)
            is_schedulable = tardiness <= 0
            if is_schedulable: schedulable_count += 1

            # کیفیت خدمات (QoS) = 1 اگر بموقع، و کاهش با تاخیر
            qos = 1.0 if tardiness == 0 else 1.0 / (1.0 + tardiness)

            results.append({
                "task_id": task.task_id,
                "device_id": task.origin_device,
                "decision": decision,  # -1 or Server ID
                "arrival": task.arrival_time,
                "finish_time": finish_time,
                "deadline": task.absolute_deadline,
                "tardiness": tardiness,
                "qos": qos,
                "is_schedulable": is_schedulable,
                "is_offloaded": is_offloaded
            })

        return results


# ==========================================
# بخش ۴: الگوریتم‌ها (Baselines)
# ==========================================

# --- Baseline 2: Pure ITBS ---
def run_baseline_itbs(simulator):
    # همه تصمیم‌ها -1 است (اجرای محلی)
    decisions = {}
    for task, _ in simulator.all_soft_tasks:
        decisions[task.task_id] = -1
    return simulator.run(decisions)


# --- Baseline 1: Genetic Algorithm  ---
def run_baseline_ga(simulator, pop_size=30, generations=20, tournament_size=3, mutation_rate=0.1, elite_fraction=0.1):
    """
    الگوریتم ژنتیک اصلاح‌شده برای تصمیم‌گیری بارسپاری.
    کروموزوم: لیستی از تصمیمات برای تمام وظایف نرم (-1 برای محلی، 0..M برای سرورها).
    Fitness: میانگین QoS (بالاتر بهتر).
    """
    tasks_list = simulator.all_soft_tasks  # [(task, idx), ...]
    num_genes = len(tasks_list)
    num_servers = len(simulator.edge_servers)

    # گزینه‌های ژن
    gene_options = [-1] + list(range(num_servers))

    # 1. جمعیت اولیه (تصادفی)
    population = []
    for _ in range(pop_size):
        chrom = [random.choice(gene_options) for _ in range(num_genes)]
        population.append(chrom)

    # تابع ارزیابی fitness
    def evaluate(chrom):
        decisions = {tasks_list[i][0].task_id: chrom[i] for i in range(num_genes)}
        results = simulator.run(decisions)
        return np.mean([r['qos'] for r in results])

    # 2. حلقه نسل‌ها
    for gen in range(generations):
        # ارزیابی fitness همه
        fitness_scores = [evaluate(chrom) for chrom in population]

        # پیدا کردن بهترین کلی
        best_idx = np.argmax(fitness_scores)
        best_fitness = fitness_scores[best_idx]
        print(f"Gen {gen}: Best Fitness = {best_fitness:.4f}")  # برای دیباگ

        # 3. Elitism: کپی بهترین elite_fraction
        num_elite = max(1, int(pop_size * elite_fraction))
        elite_indices = np.argsort(fitness_scores)[-num_elite:]
        new_population = [population[i].copy() for i in elite_indices]

        # 4. انتخاب و تولید offspring
        num_offspring = pop_size - num_elite
        for _ in range(num_offspring // 2):  # جفت‌ها برای crossover
            # Tournament Selection برای دو والد
            def tournament_select():
                candidates = random.sample(range(pop_size), tournament_size)
                best_cand = max(candidates, key=lambda x: fitness_scores[x])
                return population[best_cand].copy()

            parent1 = tournament_select()
            parent2 = tournament_select()

            # Crossover (Single Point)
            if random.random() < 0.8:  # احتمال crossover
                cut = random.randint(1, num_genes - 1)
                child1 = parent1[:cut] + parent2[cut:]
                child2 = parent2[:cut] + parent1[cut:]
                new_population.extend([child1, child2])
            else:
                new_population.extend([parent1, parent2])

        # Mutation برای offspring ها
        for child in new_population[num_elite:]:
            for i in range(num_genes):
                if random.random() < mutation_rate:
                    child[i] = random.choice(gene_options)

        # 5. جایگزینی
        population = new_population[:pop_size]  # اگر بیشتر شد، برش بده

    # 6. بهترین نهایی
    fitness_scores = [evaluate(chrom) for chrom in population]
    best_idx = np.argmax(fitness_scores)
    best_solution = population[best_idx]

    final_decisions = {tasks_list[i][0].task_id: best_solution[i] for i in range(num_genes)}
    return simulator.run(final_decisions)


# ==========================================
# بخش ۵: تحلیل و گزارش‌دهی
# ==========================================

def analyze_results(results, iot_devices, scenario_name, method_name):
    df = pd.DataFrame(results)

    # محاسبه متریک‌ها برای soft
    avg_qos = df['qos'].mean()
    makespan_soft = df['finish_time'].max()
    schedulable_rate_soft = (df['is_schedulable'].sum() / len(df)) * 100
    offloading_ratio = (df['is_offloaded'].sum() / len(df)) * 100

    # جدید: متریک برای hard (از iot_devices)
    hard_schedulable_rate = (sum(1 for d in iot_devices if d.is_hard_schedulable) / len(iot_devices)) * 100

    return {
        "Scenario": scenario_name,
        "Method": method_name,
        "Avg_QoS": avg_qos,
        "Makespan_Soft": makespan_soft,
        "Schedulable_Rate_Soft": schedulable_rate_soft,
        "Offloading_Ratio": offloading_ratio,
        "Hard_Schedulable_Rate": hard_schedulable_rate,
        "DataFrame": df
    }


def plot_charts(all_metrics):
    df_metrics = pd.DataFrame(all_metrics)

    # 1. نمودار کیفیت خدمات سامانه (Average QoS)
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="Avg_QoS", hue="Method", data=df_metrics, palette="viridis")
    plt.title("System Average Quality of Service (QoS)")
    plt.ylim(0, 1.1)
    plt.savefig("chart_avg_qos.png")
    plt.close()

    # 2. نمودار Makespan (فقط soft، چون hard آفلاین است)
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="Makespan_Soft", hue="Method", data=df_metrics, palette="magma")
    plt.title("Soft Tasks Makespan (Lower is Better)")
    plt.savefig("chart_makespan.png")
    plt.close()

    # 3. نمودار نرخ زمانبندپذیری soft
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="Schedulable_Rate_Soft", hue="Method", data=df_metrics, palette="Blues")
    plt.title("Soft Tasks Schedulability Rate (%)")
    plt.ylim(0, 105)
    plt.savefig("chart_schedulability_soft.png")
    plt.close()

    # 4. نمودار نسبت بارسپاری
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="Offloading_Ratio", hue="Method", data=df_metrics, palette="Reds")
    plt.title("Offloading Ratio (%)")
    plt.savefig("chart_offloading_ratio.png")
    plt.close()

    # 5. نمودار زمانبندی پذیری وظایف سخت (حالا واقعی)
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Scenario", y="Hard_Schedulable_Rate", hue="Method", data=df_metrics, palette="Greens")
    plt.title("Hard Tasks Schedulability Rate (%) - EDF Guaranteed")
    plt.ylim(0, 105)
    plt.savefig("chart_hard_tasks_guarantee.png")
    plt.close()

    print("All charts have been saved as PNG files.")


def save_task_table(iot_devices, scenario_name):
    tasks_data = []
    for dev in iot_devices:
        for t in dev.hard_tasks:
            tasks_data.append({
                "Scenario": scenario_name,
                "Device": dev.device_id,
                "Type": "Hard",
                "ID": t.task_id,
                "C": t.execution_time,
                "T/D": t.period,
                "Schedulable": dev.is_hard_schedulable
            })
        # همه soft tasks برای کامل بودن (اگر زیاد، می‌تونی محدود کنی)
        for t in dev.soft_tasks_stream:
            tasks_data.append({
                "Scenario": scenario_name,
                "Device": dev.device_id,
                "Type": "Soft",
                "ID": t.task_id,
                "C": t.execution_time,
                "D_rel": t.deadline_relative
            })

    df = pd.DataFrame(tasks_data)
    df.to_csv(f"table_tasks_{scenario_name}.csv", index=False)
    print(f"Task table for {scenario_name} saved to CSV (includes schedulable status).")


# ==========================================
# اجرای اصلی (Main)
# ==========================================

if __name__ == "__main__":
    # تنظیمات کلی
    SIMULATION_TIME = 2000  # زمان شبیه‌سازی
    metrics_summary = []

    # --- سناریو الف: 30 دستگاه IoT، 5 سرور لبه ---
    print("\n" + "=" * 50)
    print("Running SCENARIO A (30 IoT, 5 Edge)")
    iot_A, edge_A = generate_scenario("Scenario_A", num_iot=30, num_edge=5, hard_tasks_per_iot=20,
                                      simulation_time=SIMULATION_TIME)

    sim_A = GlobalSimulator(iot_A, edge_A)

    # اجرای Baseline 2 (Pure ITBS)
    print("Executing Baseline 2 (ITBS)...")
    res_A_itbs = run_baseline_itbs(sim_A)
    metrics_summary.append(analyze_results(res_A_itbs, iot_A, "Scenario A", "Base 2: Pure ITBS"))

    # اجرای Baseline 1 (GA اصلاح‌شده)
    print("Executing Baseline 1 (Improved GA)... (This may take a moment)")
    res_A_ga = run_baseline_ga(sim_A, pop_size=20, generations=10)  # می‌تونی افزایش بدی
    metrics_summary.append(analyze_results(res_A_ga, iot_A, "Scenario A", "Base 1: Improved GA+Offload"))

    save_task_table(iot_A, "Scenario_A")

    # --- سناریو ب: 100 دستگاه IoT، 8 سرور لبه ---
    print("\n" + "=" * 50)
    print("Running SCENARIO B (100 IoT, 8 Edge)")
    iot_B, edge_B = generate_scenario("Scenario_B", num_iot=100, num_edge=8, hard_tasks_per_iot=20,
                                      simulation_time=SIMULATION_TIME)

    sim_B = GlobalSimulator(iot_B, edge_B)

    # اجرای Baseline 2 (Pure ITBS)
    print("Executing Baseline 2 (ITBS)...")
    res_B_itbs = run_baseline_itbs(sim_B)
    metrics_summary.append(analyze_results(res_B_itbs, iot_B, "Scenario B", "Base 2: Pure ITBS"))

    # اجرای Baseline 1 (GA)
    print("Executing Baseline 1 (Improved GA)...")
    res_B_ga = run_baseline_ga(sim_B, pop_size=20, generations=10)
    metrics_summary.append(analyze_results(res_B_ga, iot_B, "Scenario B", "Base 1: Improved GA+Offload"))

    save_task_table(iot_B, "Scenario_B")

    # --- رسم نمودارها و گزارش نهایی ---
    print("\n" + "=" * 50)
    print("Generating Reports...")
    plot_charts(metrics_summary)

    # چاپ خلاصه نتایج متنی
    summary_df = pd.DataFrame(metrics_summary)
    print("\nFinal Results Summary:")
    print(summary_df[
              ["Scenario", "Method", "Avg_QoS", "Schedulable_Rate_Soft", "Hard_Schedulable_Rate", "Offloading_Ratio"]])