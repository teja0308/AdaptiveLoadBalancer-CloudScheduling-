# DT-CloudSched — Project Documentation

## Decision Tree-Based Adaptive Cloud Task Scheduling & Load Balancing

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture & File Structure](#2-architecture--file-structure)
3. [Detailed File-by-File Explanation](#3-detailed-file-by-file-explanation)
   - [models.py](#31-modelspy)
   - [simulator.py](#32-simulatorpy)
   - [features.py](#33-featurespy)
   - [schedulers.py](#34-schedulerspy)
   - [label_generator.py](#35-label_generatorpy)
   - [dt_scheduler.py](#36-dt_schedulerpy)
   - [train.py](#37-trainpy)
   - [evaluate.py](#38-evaluatepy)
   - [visualize.py](#39-visualizepy)
   - [main.py](#310-mainpy)
4. [End-to-End Pipeline Flow](#4-end-to-end-pipeline-flow)
5. [How VMs Are Created (In Detail)](#5-how-vms-are-created-in-detail)
6. [How Tasks Are Generated (In Detail)](#6-how-tasks-are-generated-in-detail)
7. [Feature Engineering Explained](#7-feature-engineering-explained)
8. [The Decision Tree — Training & Inference](#8-the-decision-tree--training--inference)
9. [Evaluation Metrics](#9-evaluation-metrics)
10. [Output Files & Plots](#10-output-files--plots)

---

## 1. Project Overview

**DT-CloudSched** is a research project that implements an intelligent cloud task scheduler using a **CART Decision Tree** classifier. The system:

- Simulates a cloud data centre with **10 heterogeneous Virtual Machines (VMs)** of varying CPU, RAM, and bandwidth capacities.
- Generates **synthetic workload traces** mimicking real cloud patterns (daily cycles, spikes, noise).
- Creates **5,000 labelled training samples** by evaluating every possible VM assignment for each task and picking the optimal one using a composite scoring function.
- Trains a **Decision Tree classifier** that learns to predict the best VM for any incoming task based on the current system state.
- Compares the DT scheduler against **4 baseline algorithms** (Round Robin, FCFS, Least Connection, Min-Min).
- Produces **6 publication-quality plots** for the research paper.

---

## 2. Architecture & File Structure

```
cc/
├── models.py              # Core data structures: VM and Task classes
├── simulator.py           # Synthetic workload trace generation & VM monitoring
├── features.py            # Feature engineering pipeline for the Decision Tree
├── schedulers.py          # 4 baseline scheduling algorithms
├── label_generator.py     # Simulation-driven training data generation
├── dt_scheduler.py        # DT-CloudSched online scheduler with feasibility filter
├── train.py               # Decision Tree training with 5-fold cross-validation
├── evaluate.py            # Discrete-event simulation engine & metrics collection
├── visualize.py           # Matplotlib plots (6 chart types)
├── main.py                # Entry point — runs the full pipeline
├── dt_cloudsched_model.joblib  # [Generated] Saved trained model
└── plots/                      # [Generated] Output plots directory
    ├── art_comparison.png
    ├── utilisation_comparison.png
    ├── scalability.png
    ├── feature_importance.png
    ├── decision_tree.png
    └── deadline_violations.png
```

**Dependency graph** (which file imports what):

```
main.py
  ├── train.py
  │     ├── label_generator.py
  │     │     ├── models.py
  │     │     ├── simulator.py → models.py
  │     │     ├── features.py → models.py
  │     │     └── schedulers.py → models.py
  │     └── features.py
  ├── evaluate.py
  │     ├── models.py
  │     ├── simulator.py
  │     ├── features.py
  │     ├── schedulers.py
  │     └── dt_scheduler.py → features.py, models.py
  └── visualize.py
        ├── evaluate.py (for SchedulerMetrics type)
        └── features.py (for feature names)
```

---

## 3. Detailed File-by-File Explanation

### 3.1 `models.py`

**Purpose:** Defines the two core data structures used across the entire project — `VM` (Virtual Machine) and `Task` (Cloud Task/Cloudlet).

#### The `VM` class

A Python `@dataclass` representing a single virtual machine in the cloud data centre.

**Attributes:**
| Attribute | Type | Description |
|-----------|------|------------|
| `vm_id` | `int` | Unique identifier (0, 1, 2, …) |
| `cpu_mips` | `float` | CPU capacity in Millions of Instructions Per Second |
| `ram_mb` | `float` | Total RAM in megabytes |
| `bandwidth` | `float` | Network bandwidth in Mbps (default: 1000) |
| `current_cpu_util` | `float` | Current CPU utilisation, range [0.0, 1.0] |
| `current_mem_util` | `float` | Current memory utilisation, range [0.0, 1.0] |
| `active_tasks` | `int` | Number of tasks currently running on this VM |
| `util_history` | `deque(maxlen=18)` | Circular buffer of last 18 CPU utilisation readings |
| `mem_history` | `deque(maxlen=18)` | Circular buffer of last 18 memory utilisation readings |

**Why `maxlen=18`?** Each monitoring reading is taken every 10 seconds. 18 readings × 10 seconds = 180 seconds = 3 minutes of history. This sliding window is used to compute the CPU utilisation trend (slope) as a feature for the Decision Tree.

**Key properties:**
- `available_cpu_mips` — How much CPU is still free: `cpu_mips × (1 - current_cpu_util)`
- `available_ram_mb` — How much RAM is still free: `ram_mb × (1 - current_mem_util)`
- `cpu_capacity_tier` — Discretises CPU into 3 tiers: 0 (low, < 2000 MIPS), 1 (mid, 2000–4000), 2 (high, > 4000)
- `ram_capacity_tier` — Same for RAM: 0 (< 4096 MB), 1 (4096–8192), 2 (> 8192)

**Key methods:**
- `record_utilisation(cpu, mem)` — Pushes new utilisation readings into the circular buffers and updates current values. Values are clipped to [0, 1].
- `assign_task(task)` — Called when a task is placed on this VM. Increments `active_tasks`, estimates the CPU/RAM load the task will add, and updates utilisation.
- `release_task(task)` — Called when a task finishes. Decrements active count and reduces utilisation.
- `reset()` — Returns the VM to idle state (used between separate simulation runs so each scheduler starts fresh).
- `clone()` — Creates an independent copy with separate history buffers.

#### The `Task` class

A `@dataclass` representing a cloud task (also called a "cloudlet" in CloudSim terminology).

**Attributes:**
| Attribute | Type | Description |
|-----------|------|------------|
| `task_id` | `int` | Unique identifier |
| `length_mi` | `float` | Computational length in Millions of Instructions (500–50,000) |
| `required_ram_mb` | `float` | RAM needed to execute (256, 512, 1024, 2048, or 4096 MB) |
| `priority` | `int` | 1 (low), 2 (medium), 3 (high) |
| `deadline_seconds` | `float` | Maximum acceptable response time |
| `arrival_time` | `float` | Simulation clock time when the task arrives |

**Key methods:**
- `exec_time_on(vm)` — Estimates execution time on a specific VM: `length_mi / vm.available_cpu_mips`. Returns infinity if the VM has no spare capacity.

#### Factory Functions

**`create_heterogeneous_vms(n=10, seed=42)`** — Creates `n` VMs with varied specs drawn from three tiers. See [Section 5](#5-how-vms-are-created-in-detail) for the full breakdown.

**`create_random_tasks(n=1000, seed=123, arrival_rate=0.5)`** — Generates `n` tasks with Poisson inter-arrival times. See [Section 6](#6-how-tasks-are-generated-in-detail) for details.

---

### 3.2 `simulator.py`

**Purpose:** Generates synthetic cloud workload traces (time-series of CPU/memory utilisation) and provides a monitoring loop that feeds these traces into VM objects step by step.

#### `generate_synthetic_trace()`

Creates a single utilisation time-series (array of float values, each in [0, 1]) that mimics real cloud workload patterns. The trace is composed of **four additive components:**

1. **Daily sinusoidal cycle** — Models the natural ebb and flow of cloud usage. High at 2:00 PM, low at 2:00 AM. The formula is:
   ```
   daily = amplitude × sin(2π × t/steps_per_day − phase_shift)
   ```
   where `phase_shift = 14/24 × 2π` so the peak aligns with 14:00 (2 PM).

2. **Random spikes** — With a small probability per step (`spike_prob = 0.005`), a sudden burst occurs. Spikes decay exponentially over subsequent steps (`spikes[i] = max(spikes[i], spikes[i-1] × 0.7)`), modelling how real load bursts gradually dissipate.

3. **Linear trend** — A slow upward or downward drift (`trend_slope × t`) simulating gradual workload growth or decline over time.

4. **Gaussian noise** — Random noise (`N(0, 0.03)`) added to simulate measurement jitter and micro-variations.

The final trace is: `base_utilisation + daily + trend + spikes + noise`, clipped to [0, 1].

**Default parameters:** 8,640 steps at 10-second intervals = 24 hours of simulated time.

#### `generate_vm_traces()`

Calls `generate_synthetic_trace()` once per VM, varying the parameters slightly for each VM (different base utilisation, amplitude, spike magnitude, trend slope) to simulate heterogeneous workload behaviour. Returns a dictionary mapping `vm_id` → `{"cpu": np.ndarray, "mem": np.ndarray}`.

#### `MonitoringSimulator` class

Feeds the pre-generated traces into VM objects one step at a time. On each `tick(step)`:
- Looks up the CPU and memory utilisation value for the given step index
- Calls `vm.record_utilisation()` to push it into the VM's circular buffer

This simulates a real monitoring agent that polls VM metrics every 10 seconds.

#### `TaskArrivalSimulator` class

A thin wrapper around `create_random_tasks()` that provides an iterator interface. Used in the evaluation engine to stream tasks into the simulation one by one.

---

### 3.3 `features.py`

**Purpose:** Builds the feature vector that the Decision Tree uses for classification. Given a `(Task, VM-list)` pair and the current simulation time, it extracts a flat numpy array of numerical features.

See [Section 7](#7-feature-engineering-explained) for a thorough explanation of every feature.

#### `extract_features(task, vm_list, sim_time)`

Returns a 1-D numpy array of length `4 + 8×M + 4` where M = number of VMs.

The feature vector has three groups:
1. **4 task features** — normalised length, RAM, priority, deadline
2. **8 features per VM × M VMs** — CPU util, mem util, active tasks, CPU tier, RAM tier, available CPU, available RAM, CPU trend slope
3. **4 temporal features** — sin/cos encoding of hour-of-day and day-of-week

For 10 VMs: `4 + 8×10 + 4 = 88 features`.

#### `_ols_slope(series)`

Computes the **Ordinary Least Squares regression slope** of a small series (the 18-point utilisation history). This tells the DT whether CPU usage on a VM is trending up (positive slope = getting busier) or down (negative slope = freeing up).

Formula: `slope = Σ((x - x̄)(y - ȳ)) / Σ((x - x̄)²)`

#### `feature_names(n_vms)`

Returns human-readable names for every feature dimension (e.g., `"vm3_cpu_util"`, `"task_deadline"`, `"sin_hour"`). Used for interpreting feature importances.

---

### 3.4 `schedulers.py`

**Purpose:** Implements four classic baseline scheduling algorithms that the DT scheduler is compared against.

#### `feasible_vms(task, vm_list)` (helper)

Filters VMs to find those that can handle the task:
- **CPU check:** VM's available MIPS ≥ 10% of the task's CPU demand (demand = `task.length_mi / task.deadline_seconds`)
- **RAM check:** VM's available RAM ≥ 50% of the task's RAM requirement
- **Fallback:** If no VM passes both checks, returns ALL VMs (to prevent task starvation)

The thresholds are intentionally relaxed (10% CPU, 50% RAM) because the simulation uses simplified resource accounting.

#### 1. Round Robin Scheduler

Assigns tasks to VMs in a cyclic order: VM 0, VM 1, VM 2, …, VM 9, VM 0, VM 1, …

- **Pros:** Simple, fair distribution
- **Cons:** Ignores VM capabilities and current load — a tiny VM gets the same share as a large one

#### 2. FCFS Scheduler (First Come First Served)

Assigns each task to the **first feasible VM** in the list. VM 0 gets loaded first, then VM 1 once VM 0 is full, etc.

- **Pros:** Simple
- **Cons:** Severely unbalanced — front VMs get overloaded while back VMs sit idle. Worst deadline violation rate.

#### 3. Least Connection Scheduler

Assigns the task to the VM with the **fewest active tasks**.

- **Pros:** Better load distribution than RR or FCFS
- **Cons:** Doesn't consider VM capacity (a small VM with 2 tasks may be more loaded than a large VM with 5 tasks)

#### 4. Min-Min Scheduler

Assigns the task to the VM with the **earliest estimated completion time** (ECT = `task.length_mi / vm.available_cpu_mips`).

- **Pros:** Task-aware, capacity-aware, fastest response time among baselines
- **Cons:** Computationally heavier, doesn't consider trends or global optimality

---

### 3.5 `label_generator.py`

**Purpose:** Creates the labelled training dataset `(X, y)` for the Decision Tree. This is the most critical step — it determines _what the DT learns to do._

#### How labelling works

For each of the 5,000 tasks:

1. **Advance the monitoring simulator** one step to get fresh VM utilisation values.
2. **Extract the feature vector** `fv` for the current `(task, VM-list)` pair.
3. **Try every VM** — compute the composite score `F` for assigning this task to each of the 10 VMs.
4. **Pick the VM with the lowest F** — this is the "optimal" assignment, used as the label `y`.
5. **Actually assign the task** to that VM (call `vm.assign_task()`) so the VM state evolves realistically.
6. **Periodically release old tasks** (every 3rd step) to prevent VMs from saturating to 100%.

#### The composite scoring function

```
F = 0.4 × normalised_response_time
  + 0.3 × (1 − mean_utilisation)
  + 0.3 × deadline_violation_penalty
```

Where:
- **Normalised response time** = `(task.length_mi / vm.available_mips) / task.deadline`, capped at 5.0. Lower is better — a fast VM gets a low score.
- **Mean utilisation** = average of (new CPU util, new memory util) after assigning the task. The `(1 − util)` term penalises under-utilised assignments, encouraging the DT to spread load evenly.
- **Deadline violation** = 1.0 if `response_time > task.deadline`, else 0.0. Heavily penalises missing deadlines.

The weights (0.4, 0.3, 0.3) balance response speed, resource efficiency, and deadline compliance.

#### Output

- `X`: numpy array of shape `(5000, 88)` — feature vectors
- `y`: numpy array of shape `(5000,)` — integer VM indices (0–9)

---

### 3.6 `dt_scheduler.py`

**Purpose:** The core of DT-CloudSched — takes a trained Decision Tree model and uses it to schedule tasks in real-time.

#### `DTCloudScheduler` class

**Constructor:** Accepts either a pre-loaded `DecisionTreeClassifier` object or a file path to a `.joblib` model.

**`schedule(task, vm_list, sim_time)` — the main method:**

1. **Feasibility filter** — Creates a boolean mask of which VMs can handle the task (same CPU/RAM thresholds as `schedulers.py`).
2. **No feasible VM?** → Push the task onto the **overflow queue** for retry later. Return `None`.
3. **Extract features** → Call `extract_features(task, vm_list, sim_time)` to build the 88-dimensional vector.
4. **DT inference** → `model.predict(fv)` returns the predicted best VM index. Inference is timed (typically < 0.1 ms).
5. **Check feasibility of prediction:**
   - If the predicted VM is feasible → **use it**.
   - If not → get the DT's **class probabilities** (`predict_proba`) and pick the feasible VM with the highest probability. This is a graceful fallback.
6. **Ultimate fallback** → If probability-based selection also fails, pick the first feasible VM.

**`retry_overflow(vm_list, sim_time)`** — Periodically called to attempt scheduling queued tasks that couldn't be placed earlier (e.g., when VMs were overloaded).

**Inference latency tracking:** Every `predict()` call is timed. The `mean_inference_ms` and `p99_inference_ms` properties report statistics. In practice, DT inference takes about **0.05–0.1 ms**, far below any real-time scheduling budget.

---

### 3.7 `train.py`

**Purpose:** Trains the CART Decision Tree classifier, evaluates it with cross-validation, prints diagnostics, and saves the model.

#### `train_decision_tree(X, y, ...)`

1. **Create the classifier** with these hyperparameters:
   - `max_depth=10` — Tree can grow up to 10 levels deep
   - `min_samples_leaf=15` — Every leaf must have at least 15 training samples (prevents overfitting)
   - `min_impurity_decrease=0.001` — A split must reduce impurity by at least 0.001 to be accepted
   - `criterion='gini'` — Uses Gini impurity for split quality measurement

2. **5-fold cross-validation** — Splits the data into 5 folds, trains on 4 and tests on 1, rotates. Reports mean accuracy ± standard deviation.

3. **Full-data training** — Fits the model on all 5,000 samples. Reports:
   - Training accuracy
   - Actual tree depth (often < `max_depth` due to pruning)
   - Number of leaf nodes

4. **Feature importance analysis** — Prints the top-15 most important features ranked by Gini importance. For example, `vm5_avail_ram` and `vm5_mem_util` are often the most important, meaning the DT heavily relies on available memory to make decisions.

5. **Save model** — Uses `joblib.dump()` to serialise the trained model to `dt_cloudsched_model.joblib`.

#### `build_and_train()`

Convenience function that chains `generate_labels()` → `train_decision_tree()` in one call.

---

### 3.8 `evaluate.py`

**Purpose:** The simulation engine that tests each scheduler on identical workloads and collects performance metrics.

#### `TaskResult` dataclass

Records the outcome of one task: which VM it went to, response time, whether the deadline was met, arrival/completion timestamps.

#### `SchedulerMetrics` dataclass

Aggregated results for one scheduler run:
- Average Response Time (ART)
- Mean CPU/Memory Utilisation
- Deadline Violation Rate
- Makespan (total time from first arrival to last completion)
- Throughput (tasks per second)
- DT inference latency (for DT-CloudSched only)

#### `_run_simulation()` — The core simulation loop

This is a **discrete time-step simulation** (not event-driven). For each task in order:

1. **Advance the monitoring simulator** → updates VM utilisation from synthetic traces.
2. **Record utilisation snapshot** → saves CPU/mem for each VM at this step.
3. **Schedule the task** → calls the scheduler's `schedule()` function to get a VM index.
4. **Compute response time** → `task.length_mi / vm.available_cpu_mips`.
5. **Check deadline compliance** → is response time ≤ task deadline?
6. **Update VM state** → call `vm.assign_task()`.
7. **Periodic task release** → every 5th step, release dummy tasks to prevent VM saturation.

After processing all tasks, it computes aggregate metrics:
- ART = mean of all response times
- Utilisation = mean of per-VM utilisation over all snapshots
- Violation rate = count of violations / total tasks
- Makespan = max(completion_times) − min(arrival_times)
- Throughput = total tasks / makespan

#### `evaluate_all_schedulers()`

Runs `_run_simulation()` for all 5 schedulers (4 baselines + DT-CloudSched) on the **same set of 1,000 tasks and same VM configuration**. This ensures a fair comparison. Prints a formatted summary table.

#### `scalability_study()`

Runs the full evaluation at different task loads: 100, 200, 300, 400, 500 tasks. Returns ART at each load level per scheduler, used for the scalability line plot.

---

### 3.9 `visualize.py`

**Purpose:** Generates 6 publication-ready matplotlib plots saved as PNG files in the `plots/` directory.

Uses the **Agg (non-interactive) backend** so plots render without needing a display.

#### Plot 1: `art_comparison.png`
**Type:** Bar chart
**Shows:** Average Response Time for each of the 5 schedulers
**Insight:** DT-CloudSched and Min-Min have the lowest ART; FCFS has the worst

#### Plot 2: `utilisation_comparison.png`
**Type:** Grouped bar chart (side-by-side CPU and MEM bars per scheduler)
**Shows:** Mean CPU and memory utilisation
**Insight:** All schedulers achieve similar utilisation because the same trace drives background load

#### Plot 3: `scalability.png`
**Type:** Line plot with markers
**Shows:** ART (y-axis) vs number of tasks (x-axis, 100–500) for all 5 schedulers
**Insight:** Shows how each scheduler's performance degrades under increasing load

#### Plot 4: `feature_importance.png`
**Type:** Horizontal bar chart
**Shows:** Top-20 feature importances from the trained Decision Tree (ranked by Gini importance)
**Insight:** RAM-related features (available RAM, memory utilisation) dominate, confirming that memory is the primary bottleneck in scheduling decisions

#### Plot 5: `decision_tree.png`
**Type:** Tree visualisation (sklearn `plot_tree`, max depth 4 for readability)
**Shows:** The actual decision tree structure with split conditions, Gini values, class labels
**Insight:** Visualises how the DT makes decisions — which features it checks first

#### Plot 6: `deadline_violations.png`
**Type:** Bar chart
**Shows:** Deadline violation rate (%) per scheduler
**Insight:** DT-CloudSched achieves 0% violations, as does Min-Min; FCFS has ~100% violations

---

### 3.10 `main.py`

**Purpose:** Orchestrates the entire pipeline in 5 sequential steps.

```
Step 1: Generate 5,000 labelled training samples + Train the Decision Tree
Step 2: Evaluate all 5 schedulers on 1,000 tasks
Step 3: Run scalability study (100, 200, 300, 400, 500 tasks)
Step 4: Generate all 6 plots
Step 5: Print final summary table
```

Run with a single command:
```bash
python main.py
```

Total runtime: approximately 25–30 seconds on a modern machine.

---

## 4. End-to-End Pipeline Flow

Here is the complete flow of what happens when you run `python main.py`:

```
┌─────────────────────────────────────────────────────────────┐
│  STEP 1: Training Data Generation & Model Training          │
│                                                             │
│  create_heterogeneous_vms(10)                               │
│       → 10 VMs with varied CPU/RAM/BW                       │
│                                                             │
│  create_random_tasks(5000, arrival_rate=0.5)                │
│       → 5000 tasks with Poisson inter-arrivals              │
│                                                             │
│  generate_vm_traces(vms)                                    │
│       → synthetic CPU/mem time-series per VM                │
│                                                             │
│  FOR each task (1 to 5000):                                 │
│    │  advance monitoring (tick)                              │
│    │  extract_features(task, vms, time)  → 88-dim vector    │
│    │  FOR each vm (0 to 9):                                 │
│    │    compute F = 0.4·RT + 0.3·(1-util) + 0.3·violation   │
│    │  best_vm = argmin(F)                                   │
│    │  X.append(feature_vector)                              │
│    │  y.append(best_vm)                                     │
│    │  vm[best_vm].assign_task(task)                         │
│    │  periodically release finished tasks                   │
│                                                             │
│  Train DecisionTreeClassifier(X, y)                         │
│    → 5-fold cross-validation                                │
│    → fit on full data                                       │
│    → save to dt_cloudsched_model.joblib                     │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 2: Evaluation (1000 tasks)                            │
│                                                             │
│  Create fresh VMs + fresh tasks (different seed)            │
│  FOR each scheduler in [RR, FCFS, LC, MinMin, DT]:         │
│    │  clone VMs (each scheduler gets clean state)           │
│    │  FOR each task:                                        │
│    │    advance monitoring                                  │
│    │    vm_idx = scheduler.schedule(task, vms)               │
│    │    response_time = task.length / vm.available_mips     │
│    │    record result (RT, deadline met?, utilisation)       │
│    │  compute: ART, util%, violations%, makespan, throughput│
│    │  store metrics                                         │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 3: Scalability Study                                  │
│                                                             │
│  FOR n_tasks in [100, 200, 300, 400, 500]:                  │
│    run evaluate_all_schedulers(n_tasks)                      │
│    record ART for each scheduler at each load level          │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 4: Generate 6 Plots                                   │
│                                                             │
│  1. ART comparison bar chart                                │
│  2. CPU/MEM utilisation grouped bars                        │
│  3. Scalability line plot (ART vs task count)               │
│  4. Feature importance horizontal bars                      │
│  5. Decision tree structure visualisation                    │
│  6. Deadline violations bar chart                           │
│                                                             │
│  All saved to plots/ directory as PNGs                      │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 5: Print Final Summary Table                          │
│                                                             │
│  Scheduler         ART    CPU%   MEM%   Viol%   Throughput  │
│  ─────────────────────────────────────────────────────────   │
│  Round Robin       18.7   37.9   29.7   46.1%   0.476      │
│  FCFS              37.7   37.9   29.7   99.8%   0.472      │
│  Least Connection  23.3   37.9   29.7   54.6%   0.472      │
│  Min-Min            5.1   37.9   29.7    0.0%   0.482      │
│  DT-CloudSched      5.9   37.9   29.7    0.0%   0.482      │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. How VMs Are Created (In Detail)

The function `create_heterogeneous_vms(n=10, seed=42)` in `models.py` creates the data centre.

### The Three Tiers

VMs are created from three capacity tiers that mimic real cloud instance families:

| Tier | Name | CPU (MIPS) | RAM (MB) | Bandwidth (Mbps) |
|------|------|-----------|----------|-------------------|
| 0 | Small | 1,000 – 2,000 | 2,048 – 4,096 | 500 – 1,000 |
| 1 | Medium | 2,000 – 4,000 | 4,096 – 8,192 | 1,000 – 2,000 |
| 2 | Large | 4,000 – 8,000 | 8,192 – 16,384 | 2,000 – 5,000 |

### How tiers are assigned

Each VM gets a tier based on `vm_id % 3`:
- VM 0, 3, 6, 9 → **Small** (Tier 0)
- VM 1, 4, 7 → **Medium** (Tier 1)
- VM 2, 5, 8 → **Large** (Tier 2)

### The random selection process

Within each tier, exact values are drawn uniformly using a seeded `RandomState`:
```python
rng = np.random.RandomState(seed)  # seed=42 for reproducibility
tier = tiers[i % 3]               # pick tier based on VM index
cpu = rng.randint(tier[0][0], tier[0][1])   # e.g., randint(1000, 2000) for small
ram = rng.randint(tier[1][0], tier[1][1])   # e.g., randint(2048, 4096) for small
bw  = rng.randint(tier[2][0], tier[2][1])   # e.g., randint(500, 1000) for small
```

### What a 10-VM data centre looks like

With `seed=42`, the 10 VMs created are something like:

```
VM 0: Small   — CPU ~1,300 MIPS, RAM ~3,200 MB,  BW ~700 Mbps
VM 1: Medium  — CPU ~3,100 MIPS, RAM ~6,400 MB,  BW ~1,500 Mbps
VM 2: Large   — CPU ~5,800 MIPS, RAM ~11,500 MB, BW ~3,200 Mbps
VM 3: Small   — CPU ~1,700 MIPS, RAM ~2,900 MB,  BW ~850 Mbps
VM 4: Medium  — CPU ~2,500 MIPS, RAM ~5,100 MB,  BW ~1,200 Mbps
VM 5: Large   — CPU ~6,500 MIPS, RAM ~14,000 MB, BW ~4,000 Mbps
VM 6: Small   — CPU ~1,100 MIPS, RAM ~3,800 MB,  BW ~600 Mbps
VM 7: Medium  — CPU ~3,600 MIPS, RAM ~7,200 MB,  BW ~1,800 Mbps
VM 8: Large   — CPU ~4,900 MIPS, RAM ~9,500 MB,  BW ~2,800 Mbps
VM 9: Small   — CPU ~1,500 MIPS, RAM ~2,500 MB,  BW ~950 Mbps
```

### Initialisation
After creation, each VM:
- Has `current_cpu_util = 0.0` and `current_mem_util = 0.0` (idle)
- Has `active_tasks = 0`
- Has its `util_history` and `mem_history` filled with 18 zeros (empty 3-minute window)

---

## 6. How Tasks Are Generated (In Detail)

The function `create_random_tasks(n=1000, seed=123, arrival_rate=0.5)` generates tasks.

### Poisson Inter-Arrival Times

Tasks don't all arrive at once — they arrive following a **Poisson process** with rate λ = 0.5 tasks/second the inter-arrival gap between consecutive tasks follows an exponential distribution:

```python
gap = rng.exponential(1.0 / arrival_rate)  # mean gap = 2 seconds
current_time += gap
```

This models real-world cloud task arrival patterns where submissions are random but with a known average rate.

### Task Attributes

For each task, attributes are sampled as follows:

| Attribute | Distribution | Range |
|-----------|-------------|-------|
| `length_mi` | Uniform | 500 – 50,000 MI |
| `required_ram_mb` | Discrete choice | {256, 512, 1024, 2048, 4096} MB |
| `priority` | Categorical | 1 (30%), 2 (50%), 3 (20%) |
| `deadline_seconds` | Proportional to length | `(length/3000) × Uniform(1.2, 3.0)` |

### Deadline calculation explained

The deadline is proportional to the task's computational length:
1. `base_time = length_mi / 3000.0` — How long the task would take on a mid-range VM (3000 MIPS)
2. Multiply by a random "slack factor" between 1.2× and 3.0×
3. Result: short tasks get tight deadlines (a few seconds), long tasks get more generous ones (up to ~50 seconds)

This ensures deadlines are challenging but not impossible.

---

## 7. Feature Engineering Explained

The feature vector has **88 dimensions** (for 10 VMs): `4 + 8×10 + 4 = 88`.

### Group 1: Task Features (4 values)

| # | Feature | Formula | Range |
|---|---------|---------|-------|
| 0 | `task_length` | `length_mi / 50000` | [0.01, 1.0] |
| 1 | `task_ram` | `required_ram_mb / 4096` | [0.06, 1.0] |
| 2 | `task_priority` | `priority / 3` | [0.33, 1.0] |
| 3 | `task_deadline` | `deadline_seconds / 200` | [0.001, ~0.25] |

All normalised via min-max scaling with known upper bounds.

### Group 2: Per-VM Features (8 values × 10 VMs = 80 values)

For each VM `i` (0 to 9):

| # | Feature | Description | Range |
|---|---------|-------------|-------|
| 0 | `vmi_cpu_util` | Current CPU utilisation | [0, 1] |
| 1 | `vmi_mem_util` | Current memory utilisation | [0, 1] |
| 2 | `vmi_active_tasks` | Running tasks / 50 (normalised) | [0, 1] |
| 3 | `vmi_cpu_tier` | CPU tier / 2 | {0, 0.5, 1} |
| 4 | `vmi_ram_tier` | RAM tier / 2 | {0, 0.5, 1} |
| 5 | `vmi_avail_cpu` | Available MIPS / 8000 | [0, 1] |
| 6 | `vmi_avail_ram` | Available RAM / 16384 | [0, 1] |
| 7 | `vmi_cpu_trend` | OLS slope of last 18 CPU readings | [-0.05, 0.05] |

The **CPU trend slope** is particularly clever — it tells the DT not just the current load but whether a VM is getting busier (positive slope → avoid it) or freeing up (negative slope → good candidate).

### Group 3: Temporal Features (4 values)

| # | Feature | Formula |
|---|---------|---------|
| 0 | `sin_hour` | `sin(2π × hour/24)` |
| 1 | `cos_hour` | `cos(2π × hour/24)` |
| 2 | `sin_day` | `sin(2π × day/7)` |
| 3 | `cos_day` | `cos(2π × day/7)` |

Sin/cos encoding is used because time is **cyclical** — 23:59 is close to 00:00, and Sunday is close to Monday. Using raw hour values would make the DT think 23 and 0 are far apart.

---

## 8. The Decision Tree — Training & Inference

### Why CART Decision Tree?

- **Interpretable** — You can visualise exactly how it makes decisions
- **Fast inference** — A single tree traversal takes < 0.1 ms
- **No feature scaling needed** — Trees are invariant to monotonic transformations
- **Handles non-linear interactions** — Through hierarchical splits

### Hyperparameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `max_depth` | 10 | Prevents overly deep trees |
| `min_samples_leaf` | 15 | Each leaf needs ≥ 15 samples to prevent overfitting |
| `min_impurity_decrease` | 0.001 | Only split if it improves purity by at least 0.001 |
| `criterion` | gini | Uses Gini impurity: $Gini = 1 - \sum_{i} p_i^2$ |

### Training Result

With 5,000 samples:
- **Tree depth:** 7 (less than max allowed 10 — pruning constraints kicked in)
- **Tree leaves:** 16
- **Training accuracy:** ~95.2%
- **CV accuracy:** ~60% ± 32% (high variance because some folds lack minority classes)

### Inference Flow

```
Input: (task, vm_list, sim_time)
  ↓
Extract 88-dim feature vector
  ↓
Tree traversal: check vm5_avail_ram > threshold?
  ├─ YES → check vm5_mem_util > threshold?
  │   ├─ YES → predict VM 2
  │   └─ NO  → check task_ram > threshold?
  │       ├─ YES → predict VM 5
  │       └─ NO  → predict VM 2
  └─ NO  → check vm2_mem_util > threshold?
      └─ ... (more splits)
  ↓
Output: VM index (e.g., 2)
  ↓
Feasibility check → if VM 2 is overloaded, pick next-best feasible VM
```

---

## 9. Evaluation Metrics

| Metric | Formula | What it measures |
|--------|---------|------------------|
| **ART** | `mean(response_times)` | Average task completion speed |
| **CPU Utilisation** | `mean(per_VM_cpu_util over all steps)` | How well CPU is used |
| **MEM Utilisation** | `mean(per_VM_mem_util over all steps)` | How well RAM is used |
| **Deadline Violation Rate** | `count(RT > deadline) / total_tasks` | SLA compliance |
| **Makespan** | `max(completion) − min(arrival)` | Total wall-clock span |
| **Throughput** | `total_tasks / makespan` | Processing rate |
| **DT Latency** | `mean(inference_times_ms)` | Scheduling overhead |

---

## 10. Output Files & Plots

### Generated Files

| File | Description |
|------|------------|
| `dt_cloudsched_model.joblib` | Serialised trained Decision Tree model (can be loaded with `joblib.load()`) |
| `plots/art_comparison.png` | Bar chart — ART comparison across 5 schedulers |
| `plots/utilisation_comparison.png` | Grouped bars — CPU and Memory utilisation |
| `plots/scalability.png` | Line plot — ART vs task count (100–500) |
| `plots/feature_importance.png` | Horizontal bars — Top-20 feature importances |
| `plots/decision_tree.png` | Tree diagram — DT structure (top 4 levels) |
| `plots/deadline_violations.png` | Bar chart — Deadline violation rate (%) per scheduler |

### How to run

```bash
cd c:\Users\tejas\OneDrive\Desktop\cc
python main.py
```

Total runtime: ~25–30 seconds.

---

*Documentation generated for the DT-CloudSched research project.*
