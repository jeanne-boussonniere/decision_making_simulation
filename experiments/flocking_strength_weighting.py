"""
Baseline: Strength Weighting

The robots might get their first opinion from the first patch they 
encounter. Each agent estimates the quality of the patch it is committed to
with a noisy Gaussian measurement, smoothed via an exponential moving
average. For each opinion, the agent averages the quality
reported by neighbours holding that opinion. If the one with the higher 
average beats the agent's own quality estimate by more than WEIGHT_THRESHOLD, 
the agent switches to it and adopts that averaged quality.
"""

from dataclasses import dataclass

from vi import Agent, Simulation, HeadlessSimulation
from vi.config import Config
from pygame import Vector2

import random 
import math

### CONSTANTS ###
PATCHES = [
    {"index": 0, "quality": 0.30, "pos": Vector2(150, 600), "radius": 112.5},  # black
    {"index": 1, "quality": 0.60, "pos": Vector2(600, 375), "radius": 112.5},  # white
    {"index": 2, "quality": 0.90, "pos": Vector2(178, 178), "radius": 28},  # brown
]
BETA_Q = 0.3
NOISE_SIGMA = 0.05
WEIGHT_THRESHOLD = 0.05

@dataclass
class FlockingConfig(Config): ... 


class FlockingAgent(Agent[FlockingConfig]): 
    def on_spawn(self):
        self.tick = 0
        self.patch = None
        self.opinion = None
        self.quality = 0.0
        self.last_obs = None
        self.avoid_sign = 1
    
    def update(self):
        self.tick += 1
        self.patch = detect_patch(self)
        if self.patch is not None:
            if self.opinion is None : 
                self.opinion = self.patch
            if self.opinion == self.patch :
                self.quality = measure_quality(self)
        neighbours = list(self.in_proximity_accuracy())
        change_opinion(self,neighbours)
        self.save_data("opinion", self.opinion if self.opinion is not None else -1)
        self.save_data("neighbours", len(neighbours))
        self.save_data("tick", self.tick)
        
    def change_position(self):
        avoid = Vector2(0, 0)
        obstacles = list(self.obstacle_intersections(scale=2))

        # When it encounters an obstacle, the agent turn randomly
        if obstacles:
            obs = obstacles[0] 

            # If the obstacle is close to the previous the agent keep going turning. Else, it turns randomly
            if self.last_obs is None or self.pos.distance_to(obs) - self.pos.distance_to(self.last_obs) > 5:
                self.avoid_sign = random.choice([-1, 1])

            self.last_obs = obs

            for obs in obstacles:
                diff = self.pos - obs
                if diff.length() > 0:
                    diff_norm = diff.normalize()
                    tangent = Vector2(-self.avoid_sign * diff_norm.y, self.avoid_sign * diff_norm.x)
                    avoid += tangent * 0.5 + diff_norm * 0.5
        else: 
            self.last_obs = None

        # For the agents to not collide (they can be on top of each other in the simulation but it's not realistic)
        neighbours = list(self.in_proximity_accuracy())
        separation = Vector2(0, 0)
        for n, _ in neighbours:
            diff = self.pos - n.pos
            if 0 < diff.length() < 20:  
                separation += diff.normalize() / diff.length()

        # Update the agent's position with the obstacle and neighbours avoidance and the bias
        if avoid.length() > 0:
            self.move += avoid.normalize() 

        if separation.length() > 0:
            self.move += separation.normalize() * 0.8

        if self.move.length() > 0:
            self.move = self.move.normalize() 

        self.pos += self.move


# Compare the position of the robot to the position of the patches to see if it is on one, and if so which one
def detect_patch(agent):
    for p in PATCHES:
        if agent.pos.distance_to(p["pos"])<p["radius"]:
            return p["index"]
    return None

# Estimate the quality of the patch with a Gaussian
def measure_quality(agent):
    true_q = PATCHES[agent.patch]["quality"]
    q_raw = random.gauss(true_q, NOISE_SIGMA)
    return BETA_Q*q_raw + (1-BETA_Q)*agent.quality

# The agent changes its opinion if the highest weighted option quality 
# exceeds own estimate by more than WEIGHT_THRESHOLD
def change_opinion(agent,neighbours):
    opinions = [0]*3
    number = [0]*3
    for n,_ in neighbours : 
        if n.opinion is not None:
            opinions[n.opinion] += n.quality
            number[n.opinion] += 1
    max_weight = 0
    new_opinion = None
    for i in range(3):
        if opinions[i] > max_weight : 
            max_weight = opinions[i]
            new_opinion = i
    new_quality = 0
    if new_opinion is not None :
        new_quality = opinions[new_opinion]/number[new_opinion]
    if new_quality > agent.quality + WEIGHT_THRESHOLD and new_opinion != agent.opinion  :
        agent.opinion = new_opinion
        agent.quality = new_quality

df = (
    HeadlessSimulation(FlockingConfig(image_rotation=True, movement_speed=1, radius=50, fps_limit=0, duration=60*300))
    .spawn_obstacle(image_path="images/arena.png",x=375,y=375)
    .spawn_site(image_path="images/black_circle.png",x=150,y=600)
    .spawn_site(image_path="images/white_circle.png",x=600,y=375)
    .spawn_site(image_path="images/brown_circle.png",x=178,y=178)
    .batch_spawn_agents(50, 
                        FlockingAgent, 
                        images=["images/triangle.png"]
                        )
    .run()
    )
df.snapshots.write_csv(f"data/weighting_simulation.csv")