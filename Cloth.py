import wgpu
import numpy as np
import ctypes

class Cloth:
    def __init__(self, device: wgpu.GPUDevice, width: int, height: int, spacing: float = 0.1):
        self.device = device
        self.width = width
        self.height = height
        self.num_vertices = width * height
        self.spacing = spacing
        self.params_struct_size = 64

        positions = np.zeros((self.num_vertices, 4), dtype=np.float32)
        for y in range(height):
            for x in range(width):
                idx = y * width + x
                positions[idx, 0] = (x - (width - 1) / 2) * spacing
                positions[idx, 1] = 0.0
                positions[idx, 2] = (y - (height - 1) / 2) * spacing
                positions[idx, 3] = 1.0

        velocities = np.zeros((self.num_vertices, 4), dtype=np.float32)
        normals = np.zeros((self.num_vertices, 4), dtype=np.float32)
        normals[:, 1] = 1.0 

        indices = []
        for y in range(height - 1):
            for x in range(width - 1):
                i0 = y * width + x
                i1 = i0 + 1
                i2 = i0 + width
                i3 = i2 + 1
                
                indices.extend([i0, i2, i2, i1, i1, i0])
                
                indices.extend([i1, i2, i2, i3, i3, i1])
        
        self.index_data = np.array(indices, dtype=np.uint32)
        self.index_count = len(indices)

        self.pos_buffer = device.create_buffer_with_data(data=positions, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.VERTEX)
        self.vel_buffer = device.create_buffer_with_data(data=velocities, usage=wgpu.BufferUsage.STORAGE)
        self.norm_buffer = device.create_buffer_with_data(data=normals, usage=wgpu.BufferUsage.STORAGE)
        self.index_buffer = device.create_buffer_with_data(data=self.index_data, usage=wgpu.BufferUsage.INDEX)
        
        self.params_buffer = device.create_buffer(
            size=self.params_struct_size, 
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )

        with open("./physics.wgsl", "r") as f:
            shader_code = f.read()
        shader_module = device.create_shader_module(code=shader_code)

        self.compute_bg_layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.uniform}},
            {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE | wgpu.ShaderStage.VERTEX, "buffer": {"type": wgpu.BufferBindingType.storage}},
            {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
            {"binding": 3, "visibility": wgpu.ShaderStage.COMPUTE | wgpu.ShaderStage.VERTEX, "buffer": {"type": wgpu.BufferBindingType.storage}},
        ])

        self.compute_bg = device.create_bind_group(
            layout=self.compute_bg_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self.params_buffer}},
                {"binding": 1, "resource": {"buffer": self.pos_buffer}},
                {"binding": 2, "resource": {"buffer": self.vel_buffer}},
                {"binding": 3, "resource": {"buffer": self.norm_buffer}},
            ]
        )

        pipeline_layout = device.create_pipeline_layout(bind_group_layouts=[self.compute_bg_layout])

        self.compute_pipeline_physics = device.create_compute_pipeline(
            layout=pipeline_layout,
            compute={"module": shader_module, "entry_point": "cs_main"}
        )
        
        self.compute_pipeline_normals = device.create_compute_pipeline(
            layout=pipeline_layout,
            compute={"module": shader_module, "entry_point": "cs_normals"}
        )

        self.camera_bg_layout = device.create_bind_group_layout(entries=[
             {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT, "buffer": {"type": wgpu.BufferBindingType.uniform}},
        ])

        render_pipeline_layout = device.create_pipeline_layout(
            bind_group_layouts=[self.compute_bg_layout, self.camera_bg_layout]
        )

        self.render_pipeline = device.create_render_pipeline(
            layout=render_pipeline_layout,
            vertex={
                "module": shader_module,
                "entry_point": "vs_main",
            },
            fragment={
                "module": shader_module,
                "entry_point": "fs_main",
                "targets": [{"format": wgpu.TextureFormat.bgra8unorm_srgb}],
            },
            primitive={
                "topology": wgpu.PrimitiveTopology.line_list,
                "cull_mode": wgpu.CullMode.none,
            },
            depth_stencil={
                "format": wgpu.TextureFormat.depth32float,
                "depth_write_enabled": True,
                "depth_compare": wgpu.CompareFunction.less,
            }
        )

    def update_params(self, dt, mass, g, k_struct, k_shear, k_bend, damping, sph_r, sph_pos):
        data = np.array([
            dt, mass, g, 
            k_struct, k_shear, k_bend, damping,
            sph_r, sph_pos[0], sph_pos[1], sph_pos[2], self.spacing,
        ], dtype=np.float32)
        
        import struct
        packed = struct.pack('12f2If', *data, self.width, self.height, 0.0)
        self.device.queue.write_buffer(self.params_buffer, 0, packed)

    def compute(self):
        command_encoder = self.device.create_command_encoder()
        cpass = command_encoder.begin_compute_pass()
        cpass.set_bind_group(0, self.compute_bg)
        
        d_x = int(np.ceil(self.width / 8))
        d_y = int(np.ceil(self.height / 8))
        
        cpass.set_pipeline(self.compute_pipeline_physics)
        cpass.dispatch_workgroups(d_x, d_y, 1)
        
        cpass.set_pipeline(self.compute_pipeline_normals)
        cpass.dispatch_workgroups(d_x, d_y, 1)
        
        cpass.end()
        self.device.queue.submit([command_encoder.finish()])

    def render(self, render_pass, camera_bind_group):
        render_pass.set_pipeline(self.render_pipeline)
        render_pass.set_bind_group(0, self.compute_bg)
        render_pass.set_bind_group(1, camera_bind_group)
        render_pass.set_index_buffer(self.index_buffer, wgpu.IndexFormat.uint32)
        render_pass.draw_indexed(self.index_count)
