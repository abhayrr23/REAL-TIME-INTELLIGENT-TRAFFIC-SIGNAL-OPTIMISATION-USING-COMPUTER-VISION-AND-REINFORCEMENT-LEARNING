# REAL-TIME-INTELLIGENT-TRAFFIC-SIGNAL-OPTIMISATION-USING-COMPUTER-VISION-AND-REINFORCEMENT-LEARNING
## Overview
Fixed-timer traffic signals waste time when traffic is uneven. This project
uses computer vision to measure vehicle density at an intersection and a
reinforcement learning agent to adjust signal timings in real time.

## Problem Statement
Reduce average vehicle waiting time and queue length compared to a
fixed-time signal.

## How It Works
1. Camera feed or video input
2. Vehicle detection and counting per lane (YOLO / OpenCV)
3. State = vehicle counts, queue length, current signal phase
4. RL agent (DQN / Q-learning) picks the next signal phase
5. Reward = reduction in total waiting time

## Tech Stack
Python, OpenCV, YOLO, PyTorch/TensorFlow, SUMO (traffic simulation)

## Results
| Metric | Fixed Timer | RL Agent |
|--------|-------------|----------|
| Avg waiting time (s) | (add) | (add) |
| Avg queue length | (add) | (add) |

## Project Structure
- detection/   vehicle detection code
- rl_agent/    environment and training
- simulation/  SUMO config files
- results/     graphs and screenshots

## How to Run
pip install -r requirements.txt
python train.py
python detect.py --video sample.mp4

## Future Work
- Multi-intersection coordination
- Emergency vehicle priority
