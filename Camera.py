import numpy as np
from numpy.typing import ArrayLike

class Camera:
    def __init__(self, fov_deg=45.0, aspect=1.0, near=0.1, far=100.0):
        self.fov_deg = fov_deg
        self.aspect = aspect
        self.near = near
        self.far = far
        
        self.center = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.radius = 10.0
        self.azimuth = np.pi / 4.0
        self.elevation = np.pi / 6.0
        
        self.is_dragging = False
        self.last_mouse_pos = (0, 0)
        self.sensitivity = 0.01
        self.zoom_speed = 0.005

    def get_position(self) -> np.ndarray:
        x = self.radius * np.cos(self.elevation) * np.sin(self.azimuth)
        y = self.radius * np.sin(self.elevation)
        z = self.radius * np.cos(self.elevation) * np.cos(self.azimuth)
        return self.center + np.array([x, y, z], dtype=np.float32)

    def get_view_matrix(self) -> np.ndarray:
        eye = self.get_position()
        target = self.center
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        f = target - eye
        f /= np.linalg.norm(f)
        
        s = np.cross(f, up)
        s /= np.linalg.norm(s)
        
        u = np.cross(s, f)

        return np.array([
            [s[0], u[0], -f[0], 0.0],
            [s[1], u[1], -f[1], 0.0],
            [s[2], u[2], -f[2], 0.0],
            [-np.dot(s, eye), -np.dot(u, eye), np.dot(f, eye), 1.0]
        ], dtype=np.float32)

    def get_projection_matrix(self) -> np.ndarray:
        f = 1.0 / np.tan(np.deg2rad(self.fov_deg) / 2.0)
        nf = 1.0 / (self.near - self.far)
        
        return np.array([
            [f / self.aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, self.far * nf, -1.0],
            [0.0, 0.0, self.far * self.near * nf, 0.0]
        ], dtype=np.float32)

    def process_event(self, event):
        if event["event_type"] == "pointer_down":
            self.is_dragging = True
            self.last_mouse_pos = (event["x"], event["y"])
            
        elif event["event_type"] == "pointer_up":
            self.is_dragging = False
            
        elif event["event_type"] == "pointer_move":
            if self.is_dragging:
                dx = event["x"] - self.last_mouse_pos[0]
                dy = event["y"] - self.last_mouse_pos[1]
                self.last_mouse_pos = (event["x"], event["y"])
                
                self.azimuth -= dx * self.sensitivity
                self.elevation += dy * self.sensitivity
                self.elevation = np.clip(self.elevation, -np.pi/2 + 0.1, np.pi/2 - 0.1)
                
        elif event["event_type"] == "wheel":
            self.radius -= event["dy"] * self.zoom_speed * self.radius
            self.radius = max(0.1, self.radius)
