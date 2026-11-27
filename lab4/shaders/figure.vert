#version 450

layout(set = 0, binding = 0, std140) uniform Scene {
    mat4 model;
    mat4 view_projection;
    mat4 light_view_projection;
    vec4 camera_position;
    vec4 light_direction;
    vec4 light_color_intensity;
    vec4 ambient_color_intensity;
    vec4 specular_shininess;
} scene;

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 0) out vec3 world_position;
layout(location = 1) out vec3 world_normal;
layout(location = 2) out vec2 uv;

void main() {
    uv = in_uv;
    vec4 position = scene.model * vec4(in_position, 1.0);
    world_position = position.xyz;
    world_normal = transpose(inverse(mat3(scene.model))) * in_normal;
    gl_Position = scene.view_projection * position;
}
