# ROS 2 Orbital Docking 🛰️

![In Gazebo, the chaser starts beside and behind the target, flies round it (orange: path flown) and docks with the target's port; the RL agent runs as a ROS 2 node and a safety monitor checks every command](results/media/dock.gif)

A reinforcement learning agent trained in MuJoCo to dock a spacecraft in 6 degrees of freedom, deployed unchanged as a **ROS 2 (Jazzy) node** flying a chaser in **Gazebo (Harmonic)**, with a **safety monitor** between the agent and the thrusters. On the same 50 starts, Gazebo and MuJoCo give the same outcome every time.

The agent itself (PPO with constraints as terminations, CaT, then SCoCaT) and how it was trained are in [Orbital-Inspection-and-Docking-RL](https://github.com/Ashwin9084/Orbital-Inspection-and-Docking-RL).

## Results

| Same 50 starts, 10–30 m from the target, all round it | Docked | Crashed | Timed out | Time to dock | Fuel (Δv) | Miss at contact | Closing speed at contact |
|---|---|---|---|---|---|---|---|
| MuJoCo, agent alone | 48 | 2 | 0 | 705 s | 54.5 cm/s | 5.9 cm | 0.47 cm/s |
| MuJoCo, agent + safety monitor | 49 | 0 | 1 | 703 s | 55.2 cm/s | 5.9 cm | 0.47 cm/s |
| **Gazebo + ROS 2, agent + safety monitor** | **49** | **0** | **1** | **703 s** | **55.5 cm/s** | **5.9 cm** | **0.47 cm/s** |

Averages over docked runs. Docking limits: within 10 cm of the port, closing slower than 2 cm/s, aligned and not spinning.

- **Gazebo matches MuJoCo start for start.** Same outcome on 50 of 50 starts, same number of safety-monitor overrides on 50 of 50, docking time within 3 s and fuel within 1.3 %.
- **The safety monitor removes the crashes.** Alone, the agent crashes into the target on 2 of 50 starts; with the monitor, 0. The cost is one start where the monitor keeps holding the chaser back until time runs out.
- **The monitor stays out of the way when the agent flies well.** It steps in on 5 of 50 starts, for 2 to 23 seconds, except the timed-out start.

Per-start results: [gazebo_eval.csv](results/gazebo_eval.csv), [mujoco_eval_monitor.csv](results/mujoco_eval_monitor.csv), [mujoco_eval_no_monitor.csv](results/mujoco_eval_no_monitor.csv).

## How it works

```mermaid
flowchart LR
    G["Gazebo<br/>OrbitalDynamics plugin"] -- /chaser/odom --> P["policy_node<br/>(RL agent)"]
    P -- /chaser/cmd_raw --> M["safety_monitor"]
    G -- /chaser/odom --> M
    M -- /chaser/cmd --> G
    M -- /safety/status --> E["episode_manager"]
    E -- /chaser/reset --> G
    G -- /chaser/odom --> E
```

- **Orbital physics** (`docking_gz_plugins`): a Gazebo system plugin in C++ that adds the Clohessy-Wiltshire forces of relative orbital motion (400 km orbit) and the torque from the rotating frame every physics step, and applies the thrust command, held between commands, in the chaser's body frame. Left alone, the chaser drifts exactly as the CW equations predict (within 0.2 mm over 860 s).
- **Policy node**: once a second (simulated time), reads the chaser's state, converts it to the training environment's conventions (velocity from the body frame to the orbital frame, quaternion order), builds the same 20-number observation and publishes the agent's force and torque.
- **Safety monitor** (runtime assurance): checks every command before it reaches the thrusters. If a hard rule would break, it replaces the force with a brake and keeps the agent's torque. Hard rules: the state is stale; following the command, the chaser could no longer stop before touching the target's body; or it could no longer slow to 2 cm/s before reaching the port. The approach cone and glide slope the agent was trained with are reported, not enforced: the agent crosses them on most successful approaches. The rules are plain numpy, independent of the training code, with unit tests.
- **Episode manager**: makes each start exactly as the MuJoCo evaluation does, teleports the chaser there, and judges docked / crash / out of bounds / timeout with the training environment's own rules.

## Code layout

```
src/docking_bringup/       world (orbit.sdf), ROS-Gazebo bridge topics, launch file
src/docking_gz_plugins/    OrbitalDynamics.cc: orbital forces, thrust command, episode reset
src/docking_policy_py/     policy_node.py, safety_monitor.py, safety_rules.py, episode_manager.py, tests
scripts/mujoco_eval.py     the MuJoCo baseline on the same starts
results/                   per-start results, GIF
```

## Run it

Needs Ubuntu 24.04, [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html), and Gazebo Harmonic with the ROS bridge:

```bash
sudo apt install ros-jazzy-ros-gz
```

Clone this repo and the agent's repo side by side, and set up the agent's Python environment (it needs [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/Ashwin9084/ROS2-Orbital-Docking.git
git clone https://github.com/Ashwin9084/Orbital-Inspection-and-Docking-RL.git
cd Orbital-Inspection-and-Docking-RL && uv sync && cd ..
```

Build:

```bash
cd ROS2-Orbital-Docking
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

Then, in four terminals, each starting with `cd ROS2-Orbital-Docking && source install/setup.bash`:

```bash
# 1. Gazebo + the bridge
ros2 launch docking_bringup sim.launch.py
# 2. the safety monitor
python3 src/docking_policy_py/docking_policy_py/safety_monitor.py --ros-args -p use_sim_time:=true
# 3. the agent (uses the agent repo's Python environment, which has PyTorch)
../Orbital-Inspection-and-Docking-RL/.venv/bin/python src/docking_policy_py/docking_policy_py/policy_node.py --ros-args -p use_sim_time:=true
# 4. the evaluation: 50 starts, about 40 minutes; results in results/gazebo_eval.csv
../Orbital-Inspection-and-Docking-RL/.venv/bin/python src/docking_policy_py/docking_policy_py/episode_manager.py --ros-args -p use_sim_time:=true -p episodes:=50
```

Unit tests for the safety rules:

```bash
PYTHONPATH=src/docking_policy_py/docking_policy_py python3 -m pytest -q src/docking_policy_py/test/test_safety_rules.py
```

MuJoCo baseline on the same starts:

```bash
../Orbital-Inspection-and-Docking-RL/.venv/bin/python scripts/mujoco_eval.py monitor results/mujoco_eval_monitor.csv
```

### On ROS 2 Lyrical (Ubuntu 26.04, Gazebo Jetty)

The same code runs on Lyrical: on the same 50 starts it gives the same outcome as Jazzy on 50 of 50 (49 docked, 1 timeout), with the same safety-monitor overrides, docking time within 2 s and fuel within 0.5 %. Install [ROS 2 Lyrical](https://docs.ros.org/en/lyrical/Installation/Ubuntu-Install-Debs.html) (`ros-lyrical-desktop`, `ros-dev-tools`), then Gazebo Jetty with the ROS bridge:

```bash
sudo apt install ros-lyrical-ros-gz
```

Lyrical uses Python 3.14, while the agent's repo pins 3.12. So the nodes get their own environment, on the system Python, with CPU PyTorch, and the agent's code is added by path:

```bash
cd ROS2-Orbital-Docking
uv venv --python /usr/bin/python3.14 --system-site-packages .venv
VIRTUAL_ENV=$PWD/.venv uv pip install --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
    torch "gymnasium[mujoco]" scipy pyyaml numpy cvxpy pytest
echo "$(cd ../Orbital-Inspection-and-Docking-RL && pwd)/src" > .venv/lib/python3.14/site-packages/rl_docking_src.pth
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
```

Then run the four terminals as above, sourcing `/opt/ros/lyrical/setup.bash` and `install/setup.bash`, with `.venv/bin/python` in place of `python3` and of the agent repo's Python.

## Caveats

- **The target is held still**, as in the evaluated agent; contact is judged from geometry, with collisions off in both simulators.
- **Both simulators share the same rigid-body model**, so this shows the ROS 2 deployment, the frame conventions and the safety layer are right, not robustness to a different spacecraft; the next step is sensor noise and thruster errors in Gazebo.
