// Vertex shader for 2D gravitational lensing visualization

struct ViewUniforms {
    view_matrix: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> view_uniforms: ViewUniforms;

struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    
    // Transform 2D position to clip space
    let world_pos = vec4<f32>(input.position, 0.0, 1.0);
    output.clip_position = view_uniforms.view_matrix * world_pos;
    
    output.color = input.color;
    
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    return input.color;
}
