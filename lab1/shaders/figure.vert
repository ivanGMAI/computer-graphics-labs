#version 450

// Одна общая матрица: projection * view * model, рассчитанная в application.cpp.
layout(push_constant) uniform Transform {
    mat4 mvp;
} transform;

layout(location = 0) in vec3 in_position;

void main() {
    gl_Position = transform.mvp * vec4(in_position, 1.0);
}
