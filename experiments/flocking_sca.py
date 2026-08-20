"""
Scarcity Cascade Algorithm (SCA) 
 
Agents build authority from rare, high-quality opinions and recruit neighbours by biasing their movements.
Each tick the agent does the following:
  1. Patch detection & quality estimate  
  2. Neighbour buffer & rarity           
  3. Cascade & authority                 
  4. Neighbour data exchange
  5. Velocity bias and opinion switch                     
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
NOISE_SIGMA = 0.05
OMEGA_POS=0.8
ETA_ADOPT = 0.35
W = 15
BETA_Q = 0.3
BETA_RHO = 0.3
AUTHORITY_THRESHOLD = 0.5
TAU_Q = 0.40
CASCADE_DECAY = 0.08
ADOPTION_MARGIN = 0.2

@dataclass
class FlockingConfig(Config): ... 


class FlockingAgent(Agent[FlockingConfig]): 
    def on_spawn(self):
        self.tick = 0
        self.patch = None
        self.opinion = None     
        self.quality = 0.0    
        self.rho = 0.0   
        self.authority = 0.0   
        self.kappa = 0      
        self.cascade_active = False
        self.bias = Vector2(0,0)
        self.last_obs = None
        self.avoid_sign = 1
        self.buffer = {}
        self.avoid = Vector2(0,0)

    def update(self):
        self.tick += 1
        # Step 1 :The agent identify on which patch it is and estimate its quality
        self.patch = detect_patch(self)
        if self.patch is not None:
            if self.opinion is None : 
                self.opinion = self.patch
            if self.opinion == self.patch :
                self.quality = measure_quality(self)

        # Step 2 : The rarity is calculated based on the information given by the neighbours
        #          No messages as we can directly access data of other agents
        neighbours = list(self.in_proximity_accuracy())
        update_buffer(self,neighbours)
        self.rho = compute_rarity(self)

        # Step 3 : If the rarity is high and the agent on a patch a cascade begins
        if self.rho >= AUTHORITY_THRESHOLD and self.quality > TAU_Q:
            if not self.cascade_active : 
                self.kappa = 0
                self.cascade_active = True
            self.authority = calculate_authority(self)
            self.kappa += 1
        elif self.cascade_active and self.patch is not None : 
            self.authority = calculate_authority(self)
            self.kappa += 1 
        else :
            self.authority = 0.0
            self.cascade_active = False

        # Step 4 : In the simulation the agents can access each other's data so no messages are sent

        # Step 5 : The velocity bias is calculated and applied to the agent after taking obstacle avoidance into account
        self.bias = measure_bias(self, neighbours)
        
        change_opinion(self,neighbours)

        self.save_data("tick", self.tick)
        self.save_data("opinion", self.opinion if self.opinion is not None else -1)
        self.save_data("quality",self.quality)
        self.save_data("rarity", self.rho)
        self.save_data("authority", self.authority)
        self.save_data("patch", self.patch if self.patch is not None else -1)
        self.save_data("neighbours", len(self.buffer))

    def change_position(self):
        self.avoid = Vector2(0, 0)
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
                    self.avoid += tangent * 0.5 + diff_norm * 0.5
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
        if self.avoid.length() > 0:
            self.move += self.avoid.normalize() 

        if separation.length() > 0:
            self.move += separation.normalize() * 0.5

        if self.bias.length() > 0 :
            self.move += self.bias
            
        if self.move.length() > 0:
            self.move = self.move.normalize() 

        self.pos += self.move

# Compare the position of the robot to the position of the patches to see if it is on one, and if so which one
def detect_patch(agent):
    for p in PATCHES:
        if agent.pos.distance_to(p["pos"])<p["radius"]:
            return p["index"]
    return None

# Estimate the quality of the patch with a Gaussian and the previous quality
def measure_quality(agent):
    true_q = PATCHES[agent.patch]["quality"]
    q_raw = random.gauss(true_q, NOISE_SIGMA)
    return BETA_Q*q_raw + (1-BETA_Q)*agent.quality
    
# Update the buffer with the opinion of the agents seen in the last W ticks
def update_buffer(agent,neighbours):
    for n,_ in neighbours : 
        agent.buffer[n.id] = {"opinion":n.opinion,"last_seen":agent.tick}
    delete = []
    for i,a in agent.buffer.items() : 
        if agent.tick - W > a["last_seen"] :
            delete.append(i)
    for id in delete : 
        del agent.buffer[id]

# Calculate the rarity of the agent's opinion based on the opinion of its neighbours
def compute_rarity(agent):
    n = len(agent.buffer)
    s = 0
    for a in agent.buffer.values() : 
        if agent.opinion == a["opinion"] : 
            s += 1
    if agent.opinion is None or agent.patch is None :
        return 0.0
    elif n == 0 : 
        return agent.rho
    else : 
        return BETA_RHO*(1-s/n)+(1-BETA_RHO)*agent.rho

# Calculate the authority of the agent. It depends on how long its cascade has been active
def calculate_authority (agent):
    if agent.quality <= 0.0 : 
        return 0.0
    g = max(0,(agent.quality-TAU_Q)/(1-TAU_Q))
    return agent.rho * g * math.exp(-CASCADE_DECAY/agent.quality * agent.kappa)

# Measure the velocity bias of the agent based on its neighbours' authorities and positions
def measure_bias(agent, neighbours):
    sum = Vector2(0,0) 
    for n,_ in neighbours : 
        if n.cascade_active :
            distance = agent.pos.distance_to(n.pos)
            weight = n.authority * math.exp(-OMEGA_POS*distance)
            dir_to_j = (n.pos - agent.pos)
            if dir_to_j.length() > 0 :
                dir_to_j = dir_to_j.normalize()
            sum += weight*dir_to_j 
    if sum.length() > 0 : 
        return ETA_ADOPT*sum.normalize()
    return Vector2(0,0)

# The agent changes its opinion if one of its neighbour has a higher authority and quality than him 
def change_opinion(agent,neighbours):
    max_A = 0
    new_opinion = None
    quality_n = 0
    for n,_ in neighbours:
        if n.authority > max_A : 
            max_A = n.authority
            new_opinion = n.opinion
            quality_n = n.quality
    if max_A > 0 and max_A > agent.authority*(1 + ADOPTION_MARGIN) and new_opinion != agent.opinion and quality_n > agent.quality :
        agent.opinion = new_opinion
        agent.cascade_active = False
        agent.kappa = 0
        agent.authority = 0.0
        agent.quality = quality_n



df = (
    Simulation(FlockingConfig(image_rotation=True, movement_speed=1, radius=50, fps_limit=60, duration=60*300))
    .spawn_obstacle(image_path="images/arena.png",x=375,y=375)
    .spawn_site(image_path="images/yellow_floor.jpg",x=375,y=375)
    .spawn_site(image_path="images/white_circle.png",x=600,y=375)
    .spawn_site(image_path="images/black_circle.png",x=150,y=600)
    .spawn_site(image_path="images/brown_circle.png",x=178,y=178)
    .batch_spawn_agents(50, 
                        FlockingAgent, 
                        images=["images/triangle.png"]
                        )
    .run()
    )
df.snapshots.write_csv(f"data/sca_simulation.csv")
