import numpy as np
import yaml

class Controller():
    def __init__(self):
        with open('params.yaml', 'r') as cfg:
            params = yaml.safe_load(cfg)
        
        # Control parameters
        self.G_sky = params["ctrl_skyhook"]["G_sky"]
        self.G_ground = params["ctrl_groundhook"]["G_ground"]
        self.G_hybrid = params["ctrl_hybrid"]["G_hybrid"]
        self.alpha = params["ctrl_hybrid"]["alpha"]
        self.damping_range = params["mech"]["damping_range"]
        self.c_s = params["mech"]["cs"]  # Passive damping coefficient
        
        # Control strategy: 'skyhook', 'groundhook', 'passive', 'hybrid'
        self.strategy = 'skyhook'  # Default to skyhook
    
    def set_strategy(self, strategy: str):
        """Set control strategy: 'skyhook', 'groundhook', 'passive', or 'hybrid'"""
        if strategy in ['skyhook', 'groundhook', 'passive', 'hybrid']:
            self.strategy = strategy
        else:
            raise ValueError(f"Unknown strategy: {strategy}. Use 'skyhook', 'groundhook', 'passive', or 'hybrid'")
    
    def skyhook_control_binary(self, x: np.ndarray) -> float:
        """
        Skyhook control: damping force based on sprung mass velocity.
        """
        x_s_dot = x[1]
        x_u_dot = x[3]
        rel_vel_susp = x_s_dot - x_u_dot
        
        if x_s_dot * rel_vel_susp > 0:
            c_eff = self.G_sky
        else:
            c_eff = self.damping_range[0]
        
        c_eff = np.clip(c_eff, self.damping_range[0], self.damping_range[1])
        fs = c_eff * rel_vel_susp
        return fs
    
    def groundhook_control_binary(self, x: np.ndarray) -> float:
        """
        Groundhook control: damping force based on unsprung mass velocity relative to road.
        """
        x_s_dot = x[1]
        x_u_dot = x[3]
        
        rel_vel_susp = x_s_dot - x_u_dot
        
        if -x_u_dot * rel_vel_susp > 0:
            c_eff = self.G_ground
        else:
            c_eff = self.damping_range[0]
        
        c_eff = np.clip(c_eff, self.damping_range[0], self.damping_range[1])
        fs = c_eff * rel_vel_susp
        return fs
    
    def skyhook_control(self, x: np.ndarray) -> float:
        x_s_dot = x[1]
        x_u_dot = x[3]
        rel_vel = x_s_dot - x_u_dot

        if abs(rel_vel) < 1e-6:
            c_eff = self.damping_range[0]

        elif x_s_dot * rel_vel > 0:
            c_eff = self.G_sky * abs(x_s_dot / rel_vel)
        else:
            c_eff = self.damping_range[0]

        c_eff = np.clip(c_eff, self.damping_range[0], self.damping_range[1])

        fs = c_eff * rel_vel
        return fs
    
    def groundhook_control(self, x: np.ndarray) -> float:
        x_s_dot = x[1]
        x_u_dot = x[3]
        rel_vel = x_s_dot - x_u_dot

        if abs(rel_vel) < 1e-6:
            c_eff = self.damping_range[0]

        elif -x_u_dot * rel_vel > 0:
            c_eff = self.G_ground * abs(x_u_dot / rel_vel)
        else:
            c_eff = self.damping_range[0]

        c_eff = np.clip(c_eff, self.damping_range[0], self.damping_range[1])

        fs = c_eff * rel_vel
        return fs
    
    def hybrid_control(self, x: np.ndarray) -> float:
        x_s_dot = x[1]
        x_u_dot = x[3]
        rel_vel = x_s_dot - x_u_dot

        if abs(rel_vel) < 1e-6:
            return self.damping_range[0] * rel_vel

        # Desired hybrid force (conceptual)
        F_des = (
            self.alpha * self.G_sky * x_s_dot
            - (1 - self.alpha) * self.G_ground * x_u_dot
        )

        # Energy dissipation condition
        if F_des * rel_vel > 0:
            c_eff = F_des / rel_vel
        else:
            c_eff = self.damping_range[0]

        c_eff = np.clip(c_eff, self.damping_range[0], self.damping_range[1])

        fs = c_eff * rel_vel
        return fs
    
    def passive_control(self, x: np.ndarray) -> float:
        x_s_dot = x[1]
        x_u_dot = x[3]
        rel_vel = x_s_dot - x_u_dot
        fs = self.c_s * rel_vel
        return fs
    
    def ctrl(self, x: np.ndarray) -> float:
        if self.strategy == 'skyhook':
            return self.skyhook_control(x)
        elif self.strategy == 'groundhook':
            return self.groundhook_control(x)
        elif self.strategy == 'hybrid':
            return self.hybrid_control(x)
        elif self.strategy == 'passive':
            return self.passive_control(x)
        elif self.strategy == 'skyhook_binary':
            return self.skyhook_control_binary(x)
        elif self.strategy == 'groundhook_binary':
            return self.groundhook_control_binary(x)
        return 0.0
