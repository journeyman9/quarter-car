import numpy as np
import yaml

class Disturbance():
    def __init__(self):
        with open('params.yaml', 'r') as cfg:
            params = yaml.safe_load(cfg)
        
        # Road profile parameters from params.yaml
        self.road_offset = params["road"]["offset"]
        self.road_amplitude = params["road"]["amplitude"]
        self.road_frequency = params["road"]["frequency"]
        self.profile_type = params["road"]["profile_type"]
        np.random.seed(42)  # For reproducibility
        
    def plan(self, x: np.ndarray, t: float) -> np.ndarray:
        """
        Generate road input x_r based on time.
        
        The planner specifies the road disturbance (external input) that the quarter car 
        system responds to. This is different from specifying damping coefficients - the 
        planner provides the road profile (x_r, x_r_dot) which acts as a disturbance, 
        and the controller then determines the appropriate damping force to respond to 
        this disturbance using skyhook or groundhook control strategies.
        
        Returns [x_r, x_r_dot] - road displacement and velocity
        """
        if self.profile_type == "sinusoidal":
            # Sinusoidal road profile
            x_r = self.road_amplitude * np.sin(2 * np.pi * self.road_frequency * t) + self.road_offset
            x_r_dot = self.road_amplitude * 2 * np.pi * self.road_frequency * np.cos(2 * np.pi * self.road_frequency * t)
        elif self.profile_type == "step":
            # Step input (bump)
            step_time = 1.0
            if t < step_time:
                x_r = 0.0
                x_r_dot = 0.0
            else:
                x_r = self.road_amplitude
                x_r_dot = 0.0
        elif self.profile_type == "random":
            # Random road profile (would need to be seeded for reproducibility)
            # For now, use a simple random walk
            x_r = self.road_amplitude * np.random.randn() * 0.1
            x_r_dot = 0.0  # Simplified
        else:
            # Default to zero
            x_r = 0.0
            x_r_dot = 0.0
        
        return np.array([x_r, x_r_dot])