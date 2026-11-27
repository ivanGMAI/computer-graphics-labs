#version 450
layout(set = 0, binding = 0, std140) uniform Scene {
    mat4 model;
    mat4 view_projection;
    mat4 light_view_projection;
} scene;
layout(location = 0) in vec3 in_position;
void main() {
    gl_Position = scene.light_view_projection * scene.model * vec4(in_position, 1.0);
}
