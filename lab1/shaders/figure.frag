#version 450

layout(location = 0) out vec4 out_color;

void main() {
    // Постоянный цвет поверхности, без процедурной раскраски и настройки в меню.
    out_color = vec4(0.35, 0.70, 0.95, 1.0);
}
