# Decision making simulations

Swarm robotics simulations, built as part of an internship on the **SCA algorithm** (Scarcity-Cascade Authority algorithm).

This repository contains experiments run on top of the third-party [`Violet`](https://github.com/m-rots/violet) multi-agent simulation platform. 

The [`thymio-experiment`](https://github.com/jeanne-boussonniere/thymio-experiment) repository runs part of these algorithms on physical Thymio robots.

## Table of contents

- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Available experiments](#available-experiments)
- [Running an experiment](#running-an-experiment)
- [Output data](#output-data)

## Project structure

```
decision_making_simulation/
├── experiments/
│   ├── flocking_velocity_averaging.py  
│   ├── flocking_quorum_sensing.py       
│   ├── flocking_strength_weighting.py  
│   └── flocking_sca.py                 
├── images/                              # Images for the arena, patches and robots
├── pyproject.toml
├── uv.lock
└── .python-version
```

## Requirements

- Python 3.13 or later
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (recommended, for dependency and environment management)
- [`violet-simulator`](https://github.com/m-rots/violet) (installed automatically via `uv`)

Install with:

```bash
git clone https://github.com/jeanne-boussonniere/decision_making_simulation.git
cd decision_making_simulation
uv sync
```


## Available experiments

| Script | Purpose |
|--------|---------|
| `experiments/flocking_velocity_averaging.py` | Agent opinion is just the patch it stands on. They average bearing directions of all their neighbours. |
| `experiments/flocking_quorum_sensing.py` | Adopts a neighbour opinion once it's held by more than 60% of nearby robots |
| `experiments/flocking_strength_weighting.py` | Switches opinion when neighbours' quality-weighted opinion is clearly higher than the agent's own |
| `experiments/flocking_sca.py` | Agents build authority from rare, high-quality opinions and recruit neighbours by biasing their movements |

## Running an experiment

Each script writes its results to a `data/` folder as a CSV.
Create the output folder first, then run from the repository root:

```bash
mkdir -p data
uv run experiments/script.py
```

You can either run a `Simulation` to see it in real time or a `HeadlessSimulation` that runs in the background.

## Output data
 
| Column | Meaning | Present in |
|--------|---------|------------|
| `tick` | Simulation step counter | All |
| `opinion` | Index of the patch the agent currently believes is best (-1 if none yet) | All |
| `patch` | Index of the patch the agent is currently on (-1 if none) | SCA only |
| `quality` | Agent's estimate of its opinion patch's quality | SCA only |
| `rarity` | How rare the agent's opinion is among its recently-seen neighbours | SCA only |
| `authority` | Agent's current authority | SCA only |
| `neighbours` | Number of agents close (50px radius) at the time or in the last W ticks (depends of the algorithm) | SCA and strength-weighting |