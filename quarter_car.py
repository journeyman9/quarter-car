import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from typing import Dict, List, Any, Optional
from simulation import Simulation
import scipy.integrate as spi
import datetime

class QuarterCar(Simulation):
    def __init__(self):
        super().__init__()
             
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"output_{timestamp_str}.csv"
    
    def quarter_car_ode(self, t, x, u) -> np.ndarray:
        """
        Quarter car ODE based on equations:
        For Sprung Mass: m_s * x_s_double_dot + fs + k_s * (x_s - x_u) = 0
        For Unsprung Mass: m_u * x_u_double_dot + fs + k_s * (x_u - x_s) + c_t * (x_u_dot - x_r_dot) + k_t * (x_u - x_r) = 0
        
        State: [x_s, x_s_dot, x_u, x_u_dot]
        Control u: damping force fs (for semi-active suspension)
        """
        x_s = x[0]
        x_s_dot = x[1]
        x_u = x[2]
        x_u_dot = x[3]
        
        # Get road input (stored as class variable)
        x_r = self.x_r
        x_r_dot = self.x_r_dot
        
        # Damping force (control input u)
        fs = u
        
        # Equations of motion
        # For sprung mass: m_s * x_s_double_dot + fs + k_s * (x_s - x_u) + end_stop_force = 0
        # Rearranged: m_s * x_s_double_dot = -fs - k_s * (x_s - x_u) - end_stop_force
        # fs is the damping force acting on the sprung mass (positive upward)
        x_s_double_dot = - (fs + self.k_s * (x_s - x_u)) / self.m_s
        
        # For unsprung mass: m_u * x_u_double_dot - fs + k_s * (x_u - x_s) - end_stop_force + c_t * (x_u_dot - x_r_dot) + k_t * (x_u - x_r) = 0
        # Note: fs and end_stop_force act in opposite direction on unsprung mass (Newton's 3rd law)
        # Rearranged: m_u * x_u_double_dot = fs - k_s * (x_u - x_s) + end_stop_force - c_t * (x_u_dot - x_r_dot) - k_t * (x_u - x_r)
        x_u_double_dot = (fs + self.k_s * (x_s - x_u) - self.k_t * (x_u - x_r)) / self.m_u
        
        # State derivative
        xd = np.array([x_s_dot, x_s_double_dot, x_u_dot, x_u_double_dot])
        
        return xd


    def reset(self, params) -> np.ndarray:
        self.t = 0
        self.dt = params["sim"]["dt"]
        self.ctr_dt = params["sim"]["ctr_dt"]
        self.time_end = params["sim"]["time_end"]

        # Mechanical parameters
        self.m_u = params["mech"]["mu"]  # Unsprung mass
        self.m_s = params["mech"]["ms"]  # Sprung mass
        self.g = params["mech"]["g"]
        self.c_t = params["mech"]["ct"]  # Tire damping
        self.c_s = params["mech"]["cs"]  # Suspension damping (passive)
        self.k_t = params["mech"]["kt"]  # Tire stiffness
        self.k_s = params["mech"]["ks"]  # Suspension stiffness
        self.damping_range = params["mech"]["damping_range"]
        self.end_stop_stiffness = params["mech"]["end_stop_stiffness"]
        self.tire_radius = params["mech"]["tire_radius"]

        self.L0 = params["mech"]["L0"]
        self.suspension_travel_min = params["mech"]["suspension_travel_limits"][0]
        self.suspension_travel_max = params["mech"]["suspension_travel_limits"][1]
        
        self.y_road_0 = 0.0
        self.y_tire_center_0 = self.tire_radius
        self.y_body_center_0 = self.tire_radius + self.L0  # nominal suspension length
        
        self.state = np.array([
            params["init"]["xs"],    # x_s initial displacement
            params["init"]["xds"],   # x_s_dot initial velocity
            params["init"]["xu"],    # x_u initial displacement
            params["init"]["xdu"]    # x_u_dot initial velocity
        ])
        
        # Initialize road input (will be updated by planner)
        self.x_r = 0.0
        self.x_r_dot = 0.0
        
        # Store road history for visualization
        self.road_history = []
        self.time_history = []
        
        self.u = 0
        return self.state
        
    def step(self, u) -> np.ndarray:
        self.u = u
        def ode_wrapper(t, x):
            return self.quarter_car_ode(t, x, u)

        sol = spi.solve_ivp(
            fun=ode_wrapper,
            t_span=(self.t, self.t + self.dt),
            y0=self.state,
            method='RK45',  # You can change this to 'BDF' if stiff
            max_step=self.dt
        )
        self.t = sol.t[-1]
        self.state = sol.y[:, -1]  # Get last state value

        return np.array(self.state)
    
    def set_road_input(self, x_r: float, x_r_dot: float):
        """Update road input for the ODE"""
        self.x_r = x_r
        self.x_r_dot = x_r_dot
        # Store history for visualization (keep last 500 points)
        self.road_history.append(x_r)
        self.time_history.append(self.t)
        if len(self.road_history) > 500:
            self.road_history.pop(0)
            self.time_history.pop(0)

    def render(self):
        # Initialize figure on first call
        if not hasattr(self, 'fig') or self.fig is None:
            plt.ion()  # Turn on interactive mode
            self.fig, self.ax = plt.subplots(figsize=(14, 8))
        
        # Clear previous frame
        self.ax.clear()
        
        # Extract state
        x_s = self.state[0]
        x_s_dot = self.state[1]
        x_u = self.state[2]
        x_u_dot = self.state[3]
        
        # Fixed axis range as requested
        self.ax.set_xlim(-1, 1)
        self.ax.axhline(0, color='k', linestyle=':', alpha=0.3)  # inertial zero
        self.ax.set_ylim(-0.1, 1.2)
        self.ax.set_aspect('equal')
        self.ax.set_title(f'Quarter Car Simulation - Time: {self.t:.3f}s', fontsize=14, fontweight='bold')
        self.ax.set_xlabel('Position (m)', fontsize=12)
        self.ax.set_ylabel('Height (m)', fontsize=12)
        
        # Draw road profile history as sinewave
        if len(self.road_history) > 10:
            # Plot road history as a line showing the sinewave profile
            # Map time to x-axis position (scaled to fit in view)
            # Show last 200 points or all if less
            num_points = min(200, len(self.road_history))
            recent_times = self.time_history[-num_points:]
            recent_roads = self.road_history[-num_points:]
            
            if len(recent_times) > 1:
                time_min = min(recent_times)
                time_max = max(recent_times)
                time_span = max(0.1, time_max - time_min)  # Avoid division by zero
                # Map time to x-axis: -0.4 to 0.4
                road_x_positions = [-0.4 + 0.8 * ((t - time_min) / time_span) for t in recent_times]
                self.ax.plot(road_x_positions, recent_roads, color='gray', linestyle='-', 
                            linewidth=2, alpha=0.7, label='Road Profile')
        
        # Draw current road position as a line
        road_y = self.y_road_0 + self.x_r
        tire_center_y = self.y_tire_center_0 + x_u
        body_center_y = self.y_body_center_0 + x_s + 0.3 # Animation adjustment

        self.ax.axhline(y=road_y, color='gray', linestyle='--', linewidth=2, alpha=0.5)
        self.ax.fill_between([-0.5, 0.5], road_y - 0.05, road_y, color='gray', alpha=0.2)
        
        # Sprung mass (car body) is 535 kg
        body_width = 0.7
        body_height = 0.2
        
        # Draw suspension spring/damper first (ensure spring is plotted over the tire)
        spring_color = 'blue'
        spring_bottom = tire_center_y
        spring_top = body_center_y

        # Draw tire (unsprung mass) - circle underneath spring
        tire_circle = plt.Circle((0, tire_center_y), self.tire_radius,
                          facecolor='darkgray', edgecolor='black', linewidth=2, alpha=0.6, zorder=4)
        self.ax.add_patch(tire_circle)
        self.ax.plot(0, tire_center_y, 'o', color='darkgray', markersize=4, label='Unsprung Mass', zorder=4)


        # Only draw spring if there's space between tire and body
        if spring_top > spring_bottom:
            self.ax.plot([0, 0], [spring_bottom, spring_top], color=spring_color, linewidth=3, 
                        label='Suspension', alpha=0.7)
            # Add spring coils visualization
            num_coils = 5
            for i in range(num_coils + 1):
                y_coil = spring_bottom + (spring_top - spring_bottom) * i / num_coils
                offset = 0.02 * np.sin(i * np.pi)
                self.ax.plot([-offset, offset], [y_coil, y_coil], 
                            color=spring_color, linewidth=2, alpha=1.0)
 
        # Draw sprung mass (car body) - rectangle
        body_x = -body_width/2
        # Shift rectangle so that its bottom aligns with body_center_y
        body_y = body_center_y
        body_rect = plt.Rectangle((body_x, body_y), body_width, body_height, 
                                 facecolor='lightblue', edgecolor='darkblue', linewidth=2, alpha=0.4)
        self.ax.add_patch(body_rect)
        # Draw the center marker at the bottom of the rectangle (connection to spring)
        self.ax.plot(0, body_y, 'bo', markersize=8, label='Sprung Mass')
        
        # Calculate suspension travel
        # Absolute vertical positions (matching animation coordinates)
        abs_pos_u = self.y_tire_center_0 + x_u
        abs_pos_s = self.y_body_center_0 + x_s
        abs_displacement = abs_pos_s - abs_pos_u
        at_min_limit = abs_displacement <= self.suspension_travel_min
        at_max_limit = abs_displacement >= self.suspension_travel_max

        # Annotate x_s with arrow (size proportional to value)
        arrow_length_s = np.clip(5*x_s, -1.1, 1.1)  # limit arrow length, Unrealistic
        self.ax.annotate(
            '', xy=(0.45, body_center_y + arrow_length_s), xytext=(0.45, body_center_y),
            arrowprops=dict(arrowstyle='->', color='red', linewidth=2)
        )
        self.ax.text(0.47, body_center_y + arrow_length_s/2,
                     f"x_s: {x_s:.3f}m", fontsize=9, verticalalignment='center', color='red')

        # Annotate x_u with arrow (size proportional to value)
        arrow_length_u = np.clip(5*x_u, -1.1, 1.1) # Unrealisitic 
        self.ax.annotate(
            '', xy=(0.55, tire_center_y + arrow_length_u), xytext=(0.55, tire_center_y),
            arrowprops=dict(arrowstyle='->', color='green', linewidth=2)
        )
        self.ax.text(0.57, tire_center_y + arrow_length_u/2,
                     f"x_u: {x_u:.3f}m", fontsize=9, verticalalignment='center', color='green')
        info_text = f'State:\n'
        info_text += f'x_s abs = {abs_pos_s:.3f} m\n'
        info_text += f'x_s_dot = {x_s_dot:.3f} m/s\n'
        info_text += f'x_u abs = {abs_pos_u:.3f} m\n'
        info_text += f'x_u_dot = {x_u_dot:.3f} m/s\n'
        info_text += f'\nSuspension:\n'
        info_text += f'L0 + xs-xu = {abs_displacement:.4f} m\n'
        if at_min_limit:
            info_text += f'[MIN LIMIT!]\n'
        elif at_max_limit:
            info_text += f'[MAX LIMIT!]\n'
        else:
            info_text += f'[{self.suspension_travel_min:.3f} - {self.suspension_travel_max:.3f}]\n'
        info_text += f'\nRoad:\n'
        info_text += f'x_r = {self.x_r:.3f} m\n'
        info_text += f'x_r_dot = {self.x_r_dot:.3f} m/s\n'
        info_text += f'\nControl:\n'
        info_text += f'fs = {self.u:.2f} N'
        
        self.ax.text(0.02, 0.98, info_text, transform=self.ax.transAxes,
                    fontsize=9, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', 
                    alpha=0.9, edgecolor='black', linewidth=1))
        
        # Add legend
        self.ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
        
        plt.tight_layout()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)  # Small pause to allow rendering
