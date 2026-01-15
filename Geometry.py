import numpy as np

def generate_sphere_mesh(radius: float = 1.0, slices: int = 32, stacks: int = 16):
    phi = np.linspace(0, np.pi, stacks + 1)
    theta = np.linspace(0, 2 * np.pi, slices + 1)

    phi_grid, theta_grid = np.meshgrid(phi, theta, indexing='ij')

    x = radius * np.sin(phi_grid) * np.cos(theta_grid)
    y = radius * np.cos(phi_grid)
    z = radius * np.sin(phi_grid) * np.sin(theta_grid)

    nx = x / radius
    ny = y / radius
    nz = z / radius

    u = 1.0 - (theta_grid / (2 * np.pi))
    v = phi_grid / np.pi

    vertices_data = np.stack([x, y, z, nx, ny, nz, u, v], axis=-1).reshape(-1, 8).astype(np.float32)

    indices = []
    for i in range(stacks):
        k1 = i * (slices + 1)
        k2 = k1 + (slices + 1)
        
        idx_base = np.arange(slices, dtype=np.uint32)
        
        indices.append(np.stack([k1 + idx_base, k2 + idx_base, k1 + 1 + idx_base], axis=-1))
        
        indices.append(np.stack([k1 + 1 + idx_base, k2 + idx_base, k2 + 1 + idx_base], axis=-1))

    indices_data = np.concatenate(indices).flatten().astype(np.uint32)

    return vertices_data, indices_data
