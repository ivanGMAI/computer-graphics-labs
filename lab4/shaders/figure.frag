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

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 world_normal;
layout(location = 2) in vec2 uv;
layout(set = 0, binding = 1) uniform sampler2D albedo_texture;
layout(set = 0, binding = 2) uniform sampler2DShadow shadow_map;
layout(location = 0) out vec4 out_color;

float visibility() {
    vec4 clip = scene.light_view_projection * vec4(world_position, 1.0);
    vec3 projected = clip.xyz / clip.w;
    vec2 shadow_uv = projected.xy * 0.5 + 0.5;
    // За пределами ортографической камеры затенение не вычисляется.
    if (projected.z < 0.0 || projected.z > 1.0 ||
        any(lessThan(shadow_uv, vec2(0.0))) || any(greaterThan(shadow_uv, vec2(1.0)))) return 1.0;
    return texture(shadow_map, vec3(shadow_uv, projected.z));
}

void main() {
    vec3 albedo = texture(albedo_texture, uv).rgb;
    vec3 N = normalize(world_normal);
    vec3 L = normalize(-scene.light_direction.xyz);
    vec3 V = normalize(scene.camera_position.xyz - world_position);
    float diffuse = max(dot(N, L), 0.0);
    float specular = 0.0;
    // Блинн–Фонг: блик зависит от угла нормали к полувектору между светом и наблюдателем.
    if (diffuse > 0.0 && length(L + V) > 0.0001) {
        vec3 H = normalize(L + V);
        specular = pow(max(dot(N, H), 0.0), scene.specular_shininess.w);
    }
    vec3 ambient = scene.ambient_color_intensity.rgb * scene.ambient_color_intensity.w * albedo;
    vec3 light = scene.light_color_intensity.rgb * scene.light_color_intensity.w;
    vec3 color = ambient + visibility() * light * (albedo * diffuse + scene.specular_shininess.rgb * specular);
    out_color = vec4(color, 1.0);
}
