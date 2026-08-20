"""
Baseline: Quorum Sensing

The robots might get their first opinion from the first patch they 
encounter. Then they may change their opinion if more than 60% of 
their neighbours share the same opinion.
"""

from dataclasses import dataclass

from vi import Agent, Simulation, HeadlessSimulation
from vi.config import Config
from pygame import Vector2

import random 
import math

### CONSTANTS ###
PATCHES = [
    {"index": 0, "pos": Vector2(150, 600), "radius": 112.5},  # black
    {"index": 1, "pos": Vector2(600, 375), "radius": 112.5},  # white
    {"index": 2, "pos": Vector2(178, 178), "radius": 28},  # brown
]
QUORUM_THRESHOLD = 0.6

@dataclass
class FlockingConfig(Config): ... 


class FlockingAgent(Agent[FlockingConfig]): 
    def on_spawn(self):
        self.tick = 0
        self.patch = None
        self.opinion = None
        self.last_obs = None
        self.avoid_sign = 1
    
    def update(self):
        self.tick += 1
        self.patch = detect_patch(self)
        if self.patch is not None:
            if self.opinion is None : 
                self.opinion = self.patch
        neighbours = list(self.in_proximity_accuracy())
        change_opinion(self,neighbours)
        self.save_data("opinion", self.opinion if self.opinion is not None else -1)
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

# The agent changes its opinion if more than 60% of its neighbours share the same opinion
def change_opinion(agent,neighbours):
    opinions = [0]*3
    for n,_ in neighbours : 
        if n.opinion is not None:
            opinions[n.opinion] += 1
    max_votes = 0
    new_opinion = None
    for i in range(3):
        if opinions[i] > max_votes : 
            max_votes = opinions[i]
            new_opinion = i
    if len(neighbours) > 0:
        quorum = max_votes/len(neighbours)
    else : 
        quorum = 0
    if quorum != 0 and quorum > QUORUM_THRESHOLD and new_opinion != agent.opinion :
        agent.opinion = new_opinion

for i in range(30):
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
    df.snapshots.write_csv(f"data/quorum_simulation_{i}.csv")