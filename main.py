import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from quarter_car import QuarterCar
from factory import Factory
from planner import Disturbance
from controller import Controller
import yaml

def main():
    with open('params.yaml', 'r') as cfg:
        params = yaml.safe_load(cfg)
        
    factory = Factory()
    factory.register("quarter_car", QuarterCar)
    sim = factory.create("quarter_car")
    
    x = sim.reset(params)

    steps_per_ctrl = int(sim.ctr_dt / sim.dt)
    total_steps = int(sim.time_end / sim.dt)
    
    disturbance = Disturbance()
    x_r = disturbance.plan(x, t=0.0)
    sim.set_road_input(x_r[0], x_r[1])  # Initialize road input
    
    ctr = Controller()
    # Set control strategy: 'skyhook', 'groundhook', or 'passive'
    # Groundhook is better for stabilizing unsprung mass
    ctr.set_strategy(params["ctrl"]["method"])
    u = 0

    done = False
    i = 0
    max_position = params["mech"]["max_position"]  # Maximum allowed position (m) before termination
    max_velocity = params["mech"]["max_velocity"]   # Maximum allowed velocity (m/s) before termination
    L0 = params["mech"]["L0"]
    
    while not done:
        # Update road input every simulation step (it's an external disturbance)
        x_r = disturbance.plan(x, t=sim.t)
        sim.set_road_input(x_r[0], x_r[1])  # Update road input in simulation
        
        # Update control at control frequency
        if i % steps_per_ctrl == 0:
            u = ctr.ctrl(x)
        
        # Log simulation data
        #sim.log(i, x, x_r, u, sim.t)
        
        x = sim.step(u)
        
        abs_displacement = L0 + x[0] - x[2]
        if abs_displacement <= sim.suspension_travel_min:
            if i % 100 == 0:  # Only print occasionally
                print(f"Warning: Suspension at minimum travel limit (L0 + xs-xu={abs_displacement:.4f} m) at t={sim.t:.3f} s")
        elif abs_displacement >= sim.suspension_travel_max:
            if i % 100 == 0:  # Only print occasionally
                print(f"Warning: Suspension at maximum travel limit (L0 + xs-xu={abs_displacement:.4f} m) at t={sim.t:.3f} s")
        
        # Check for instability - terminate early if positions or velocities become too large
        if (abs(x[0]) > max_position or abs(x[2]) > max_position or 
            abs(x[1]) > max_velocity or abs(x[3]) > max_velocity):
            print(f"Simulation unstable! Terminating early at t={sim.t:.3f} s")
            print(f"  x_s: {x[0]:.3f} m, x_s_dot: {x[1]:.3f} m/s")
            print(f"  x_u: {x[2]:.3f} m, x_u_dot: {x[3]:.3f} m/s")
            done = True
            break
        
        if i % 100 == 0:
            sim.render()
            print(f"Time: {sim.t:.3f} s, x_s: {x[0]:.3f} m, x_u: {x[2]:.3f} m, x_r: {x_r[0]:.3f} m")
        
        if i >= total_steps-1:
            done = True

        i += 1
        
    print("Simulation finished.")
    # Final render to show end state
    sim.render()
    
    # Close the plot window automatically after a brief pause
    plt.pause(2.0)  # Show final state for 2 seconds
    plt.close('all')  # Close all figure windows
    print("Animation window closed.")

if __name__ == "__main__":
    main()
