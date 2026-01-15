from rendercanvas.auto import RenderCanvas, loop
import wgpu
import numpy as np
from Camera import Camera
from Cloth import Cloth
from Geometry import generate_sphere_mesh

try:
    from imgui_bundle import imgui
    IMGUI_AVAILABLE = True
except ImportError:
    print("Warning: imgui_bundle not installed. UI will be disabled.")
    IMGUI_AVAILABLE = False


class SimApp:
    def __init__(self):
        self.canvas = RenderCanvas(size=(1024, 1068), title="GPU Cloth Simulation", max_fps=60)
        
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.device = adapter.request_device_sync(required_features=["vertex-writable-storage"])
        
        self.context = self.canvas.get_wgpu_context()
        self.format = wgpu.TextureFormat.bgra8unorm_srgb
        self.context.configure(device=self.device, format=self.format)

        self.camera = Camera(fov_deg=45, aspect=1024/768, near=0.1, far=100.0)
        self.cloth = Cloth(self.device, width=64, height=64, spacing=0.1)

        sph_v, sph_i = generate_sphere_mesh(radius=1.0, slices=32, stacks=16)
        self.sph_idx_count = sph_i.size
        
        self.sph_v_buf = self.device.create_buffer_with_data(data=sph_v, usage=wgpu.BufferUsage.VERTEX)
        self.sph_i_buf = self.device.create_buffer_with_data(data=sph_i, usage=wgpu.BufferUsage.INDEX)

        self.params = {
            "mass": 0.3,
            "gravity": 5.81,
            "k_struct": 200.0,    
            "k_shear": 100.0,
            "k_bend": 50.0,
            "damping": 5.0,
            "sphere_r": 2,
            "sphere_pos": [0.0, -3.0, 0.0],
            "dt": 0.016
        }
        
        self.substeps = 10 

        self.cam_buf = self.device.create_buffer(size=160, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        
        self.cam_bg_cloth = self.device.create_bind_group(
            layout=self.cloth.camera_bg_layout,
            entries=[{"binding": 0, "resource": {"buffer": self.cam_buf}}]
        )

        self.create_sphere_pipeline()
        self.canvas.add_event_handler(self.handle_event, "pointer_down", "pointer_up", "pointer_move", "wheel", "resize")

    def create_sphere_pipeline(self):
        shader_code = """
        struct CameraUniform { light: vec4<f32>, view: mat4x4<f32>, proj: mat4x4<f32>, pos: vec4<f32>, };
        struct ModelUniform { transform: mat4x4<f32>, color: vec4<f32>, };
        @group(0) @binding(0) var<uniform> camera: CameraUniform;
        @group(1) @binding(0) var<uniform> model: ModelUniform;
        struct VertexInput { @location(0) pos: vec3<f32>, @location(1) norm: vec3<f32>, @location(2) uv: vec2<f32>, };
        struct VertexOutput { @builtin(position) clip_pos: vec4<f32>, @location(0) world_norm: vec3<f32>, @location(1) world_pos: vec3<f32>, };
        @vertex fn vs_main(in: VertexInput) -> VertexOutput {
            var out: VertexOutput;
            let world_pos = model.transform * vec4<f32>(in.pos, 1.0);
            out.world_pos = world_pos.xyz;
            out.world_norm = (model.transform * vec4<f32>(in.norm, 0.0)).xyz;
            out.clip_pos = camera.proj * camera.view * world_pos;
            return out;
        }
        @fragment fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
            let N = normalize(in.world_norm);
            let L = normalize(vec3<f32>(5.0, 10.0, 5.0) - in.world_pos);
            let diffuse = max(dot(N, L), 0.2);
            return vec4<f32>(model.color.rgb * diffuse, 1.0);
        }
        """
        shader = self.device.create_shader_module(code=shader_code)
        bg_layout_cam = self.device.create_bind_group_layout(entries=[{"binding": 0, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT, "buffer": {"type": wgpu.BufferBindingType.uniform}}])
        bg_layout_model = self.device.create_bind_group_layout(entries=[{"binding": 0, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT, "buffer": {"type": wgpu.BufferBindingType.uniform}}])
        pipeline_layout = self.device.create_pipeline_layout(bind_group_layouts=[bg_layout_cam, bg_layout_model])
        self.sph_bg_cam = self.device.create_bind_group(layout=bg_layout_cam, entries=[{"binding": 0, "resource": {"buffer": self.cam_buf}}])
        self.sph_uniform_buf = self.device.create_buffer(size=80, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.sph_bg_model = self.device.create_bind_group(layout=bg_layout_model, entries=[{"binding": 0, "resource": {"buffer": self.sph_uniform_buf}}])
        self.sphere_pipeline = self.device.create_render_pipeline(layout=pipeline_layout, vertex={"module": shader, "entry_point": "vs_main", "buffers": [{"array_stride": 32, "step_mode": wgpu.VertexStepMode.vertex, "attributes": [{"format": wgpu.VertexFormat.float32x3, "offset": 0, "shader_location": 0}, {"format": wgpu.VertexFormat.float32x3, "offset": 12, "shader_location": 1}, {"format": wgpu.VertexFormat.float32x2, "offset": 24, "shader_location": 2}]}]}, fragment={"module": shader, "entry_point": "fs_main", "targets": [{"format": self.format, "blend": {"color": {}, "alpha": {}}}]}, primitive={"topology": wgpu.PrimitiveTopology.triangle_list, "cull_mode": wgpu.CullMode.back}, depth_stencil={"format": wgpu.TextureFormat.depth32float, "depth_write_enabled": True, "depth_compare": wgpu.CompareFunction.less})

    def handle_event(self, event):
        if event["event_type"] == "resize":
             w, h = event["width"], event["height"]
             self.camera.aspect = w / h
        self.camera.process_event(event)

    def loop(self):
        self.camera.center = np.array(self.params["sphere_pos"], dtype=np.float32)
        view = self.camera.get_view_matrix()
        proj = self.camera.get_projection_matrix()
        cam_pos = self.camera.get_position()
        light_pos = np.array([5.0, 10.0, 5.0, 1.0], dtype=np.float32)
        
        cam_data = light_pos.tobytes()
        cam_data += view.tobytes()
        cam_data += proj.tobytes()
        cam_data += np.append(cam_pos, 1.0).astype(np.float32).tobytes()
        self.device.queue.write_buffer(self.cam_buf, 0, cam_data)

        current_dt = self.params["dt"]
        dt_per_step = current_dt / self.substeps
        
        self.cloth.update_params(
            dt=dt_per_step,
            mass=self.params["mass"],
            g=self.params["gravity"],
            k_struct=self.params["k_struct"],
            k_shear=self.params["k_shear"],
            k_bend=self.params["k_bend"],
            damping=self.params["damping"],
            sph_r=self.params["sphere_r"],
            sph_pos=self.params["sphere_pos"]
        )
        
        for _ in range(self.substeps):
            self.cloth.compute()

        r = self.params["sphere_r"]
        px, py, pz = self.params["sphere_pos"]
        model_mat = np.array([r, 0, 0, 0, 0, r, 0, 0, 0, 0, r, 0, px, py, pz, 1], dtype=np.float32)
        color = np.array([0.8, 0.2, 0.2, 1.0], dtype=np.float32)
        sph_data = model_mat.tobytes() + color.tobytes()
        self.device.queue.write_buffer(self.sph_uniform_buf, 0, sph_data)

        current_texture = self.context.get_current_texture()
        depth_texture = self.device.create_texture(size=current_texture.size, format=wgpu.TextureFormat.depth32float, usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
        encoder = self.device.create_command_encoder()
        rpass = encoder.begin_render_pass(
            color_attachments=[{"view": current_texture.create_view(), "resolve_target": None, "clear_value": (0.1, 0.1, 0.15, 1.0), "load_op": wgpu.LoadOp.clear, "store_op": wgpu.StoreOp.store}],
            depth_stencil_attachment={"view": depth_texture.create_view(), "depth_clear_value": 1.0, "depth_load_op": wgpu.LoadOp.clear, "depth_store_op": wgpu.StoreOp.store}
        )

        self.cloth.render(rpass, self.cam_bg_cloth)
        
        rpass.set_pipeline(self.sphere_pipeline)
        rpass.set_bind_group(0, self.sph_bg_cam)
        rpass.set_bind_group(1, self.sph_bg_model)
        rpass.set_vertex_buffer(0, self.sph_v_buf)
        rpass.set_index_buffer(self.sph_i_buf, wgpu.IndexFormat.uint32)
        rpass.draw_indexed(self.sph_idx_count)
        
        rpass.end()
        self.device.queue.submit([encoder.finish()])
        self.canvas.request_draw()

    def run(self):
        self.canvas.request_draw(self.loop)
        loop.run()

if __name__ == "__main__":
    SimApp().run()
