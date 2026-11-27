#include "application.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <imgui.h>

#include "geometry.hpp"
#include "graphics.hpp"
#include "math.hpp"

namespace application {
namespace {

// Один набор данных для одного тора, камеры и единственного направленного света.
// vec4-поля обеспечивают ту же раскладку std140, что и в шейдерах.
struct alignas(16) Uniforms {
    math::Mat4 model;
    math::Mat4 view_projection;
    float camera_position[4];
    float light_direction[4];
    float light_color_intensity[4];
    float ambient_color_intensity[4];
    float specular_shininess[4];
};
static_assert(sizeof(Uniforms) == 208);
static_assert(offsetof(Uniforms, camera_position) == 128);
static_assert(offsetof(Uniforms, specular_shininess) == 192);

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;
graphics::Buffer uniform_buffer;
graphics::Texture texture;
VkDeviceSize uniform_stride = 0;
uint32_t index_count = 0;
Uniforms uniforms{};

math::Vec3 camera_position = {3.0f, 3.0f, 5.0f};
float camera_yaw = -31.0f;
float camera_pitch = -27.2f;
float camera_roll = 0.0f;
float fov = 60.0f;
float near_plane = 0.1f;
float far_plane = 100.0f;
float light_direction[3] = {-1.0f, -1.0f, -1.0f};
float light_color[3] = {1.0f, 1.0f, 1.0f};
float light_intensity = 1.0f;
float ambient_color[3] = {1.0f, 1.0f, 1.0f};
float ambient_intensity = 0.1f;
float specular_color[3] = {1.0f, 1.0f, 1.0f};
float shininess = 32.0f;

// Камера задаётся позицией, тремя углами и параметрами перспективы.
void updateUniforms() {
    const float yaw = math::radians(camera_yaw), pitch = math::radians(camera_pitch);
    const math::Vec3 forward = {std::cos(pitch) * std::sin(yaw), std::sin(pitch),
                               -std::cos(pitch) * std::cos(yaw)};
    const math::Vec3 right = math::normalize(math::cross(forward, {0.0f, 1.0f, 0.0f}));
    const math::Vec3 up = math::cross(right, forward);
    const float roll = math::radians(camera_roll);
    const math::Vec3 camera_up = up * std::cos(roll) + right * std::sin(roll);
    const math::Mat4 view = math::lookAt(camera_position, camera_position + forward, camera_up);
    const auto extent = graphics::internal::context.swapchain_extent;
    const math::Mat4 projection = math::perspective(math::radians(fov),
        float(extent.width) / float(extent.height), near_plane, far_plane);
    uniforms.model = math::identity();
    uniforms.view_projection = projection * view;
    uniforms.camera_position[0] = camera_position.x;
    uniforms.camera_position[1] = camera_position.y;
    uniforms.camera_position[2] = camera_position.z;

    // Направление означает ход лучей; нулевой вектор заменяем направлением вниз.
    math::Vec3 direction = {light_direction[0], light_direction[1], light_direction[2]};
    if (math::dot(direction, direction) < 1e-8f) direction = {0.0f, -1.0f, 0.0f};
    direction = math::normalize(direction);
    uniforms.light_direction[0] = direction.x;
    uniforms.light_direction[1] = direction.y;
    uniforms.light_direction[2] = direction.z;
    std::copy_n(light_color, 3, uniforms.light_color_intensity);
    uniforms.light_color_intensity[3] = light_intensity;
    std::copy_n(ambient_color, 3, uniforms.ambient_color_intensity);
    uniforms.ambient_color_intensity[3] = ambient_intensity;
    std::copy_n(specular_color, 3, uniforms.specular_shininess);
    uniforms.specular_shininess[3] = shininess;
}

bool createMesh() {
    const geometry::Mesh mesh = geometry::makeTorus(1.0f, 0.4f, 32, 16);
    const size_t vertex_size = mesh.vertices.size() * sizeof(geometry::Vertex);
    const size_t index_size = mesh.indices.size() * sizeof(uint32_t);
    // Staging-буферы временные; итоговая геометрия находится в DEVICE_LOCAL памяти.
    if (!graphics::createDeviceLocalBuffer(mesh.vertices.data(), vertex_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
        !graphics::createDeviceLocalBuffer(mesh.indices.data(), index_size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer)) return false;
    index_count = uint32_t(mesh.indices.size());
    return true;
}

// Один набор: динамический uniform-буфер (массив записей) и одна пара изображение-сэмплер.
bool createDescriptors() {
    auto& context = graphics::internal::context;
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(context.physical_device, &properties);
    const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
    uniform_stride = (sizeof(Uniforms) + alignment - 1) / alignment * alignment;
    // В базовой сцене один тор: массив содержит одну выровненную запись.
    if (!graphics::createHostVisibleBuffer(uniform_stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, uniform_buffer)) return false;
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    const VkDescriptorSetLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = bindings,
    };
    if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr, &descriptor_layout) != VK_SUCCESS) return false;
    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
    };
    const VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 2,
        .pPoolSizes = pool_sizes,
    };
    if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) return false;
    const VkDescriptorSetAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &descriptor_layout,
    };
    if (vkAllocateDescriptorSets(context.device, &allocate_info, &descriptor_set) != VK_SUCCESS) return false;
    const VkDescriptorBufferInfo buffer_info = {uniform_buffer.buffer, 0, sizeof(Uniforms)};
    const VkDescriptorImageInfo image_info = {texture.sampler, texture.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkWriteDescriptorSet writes[] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = descriptor_set,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            .pBufferInfo = &buffer_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = descriptor_set,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &image_info,
        },
    };
    vkUpdateDescriptorSets(context.device, 2, writes, 0, nullptr);
    return true;
}

bool createPipeline() {
    auto& context = graphics::internal::context;
    const VkPipelineLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &descriptor_layout,
    };
    if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) return false;
    const VkShaderModule vertex_shader = graphics::loadShaderModule("shaders/figure.vert.spv");
    const VkShaderModule fragment_shader = graphics::loadShaderModule("shaders/figure.frag.spv");
    if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
        vkDestroyShaderModule(context.device, vertex_shader, nullptr);
        vkDestroyShaderModule(context.device, fragment_shader, nullptr);
        return false;
    }
    const VkVertexInputBindingDescription binding = {0, sizeof(geometry::Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attributes[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(geometry::Vertex, position)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(geometry::Vertex, normal)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(geometry::Vertex, uv)},
    };
    const graphics::PipelineDescription description = {
        .vertex_shader = vertex_shader,
        .fragment_shader = fragment_shader,
        .layout = pipeline_layout,
        .vertex_binding = &binding,
        .vertex_attributes = attributes,
        .vertex_attribute_count = sizeof(attributes) / sizeof(attributes[0]),
    };
    pipeline = graphics::createGraphicsPipeline(description);
    vkDestroyShaderModule(context.device, vertex_shader, nullptr);
    vkDestroyShaderModule(context.device, fragment_shader, nullptr);
    return pipeline != VK_NULL_HANDLE;
}

} // namespace

// 1. Подготавливаем геометрию, данные сцены и конвейер.
bool initialize() {
    if (!createMesh() || !graphics::loadTexture("textures/torus.png", texture) ||
        !createDescriptors() || !createPipeline()) {
        std::cerr << "Failed to initialize lab 3 resources\n";
        shutdown();
        return false;
    }
    return true;
}

// 2. Все параметры базового задания меняются через ImGui; анимации и дополнительных источников нет.
void update() {
    ImGui::SetNextWindowSize({390.0f, 0.0f}, ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab 3: Texture mapping");
    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::DragFloat3("Position", &camera_position.x, 0.05f);
        ImGui::SliderFloat("Yaw", &camera_yaw, -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch", &camera_pitch, -89.0f, 89.0f);
        ImGui::SliderFloat("Roll", &camera_roll, -180.0f, 180.0f);
        ImGui::SliderFloat("FOV", &fov, 10.0f, 120.0f);
        ImGui::DragFloatRange2("Near / far", &near_plane, &far_plane, 0.05f, 0.01f, 500.0f);
        near_plane = std::max(near_plane, 0.01f);
        far_plane = std::max(far_plane, near_plane + 0.01f);
        if (ImGui::Button("Reset camera")) {
            camera_position = {3.0f, 3.0f, 5.0f};
            camera_yaw = -31.0f; camera_pitch = -27.2f; camera_roll = 0.0f;
            fov = 60.0f; near_plane = 0.1f; far_plane = 100.0f;
        }
    }
    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::DragFloat3("Ray direction", light_direction, 0.02f);
        ImGui::ColorEdit3("Light color", light_color);
        ImGui::SliderFloat("Intensity", &light_intensity, 0.0f, 5.0f);
    }
    if (ImGui::CollapsingHeader("Ambient", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Ambient color", ambient_color);
        ImGui::SliderFloat("Ambient intensity", &ambient_intensity, 0.0f, 1.0f);
    }
    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextUnformatted("Albedo: textures/torus.png");
        ImGui::ColorEdit3("Specular color", specular_color);
        ImGui::SliderFloat("Shininess", &shininess, 1.0f, 256.0f);
    }
    ImGui::End();
    updateUniforms();
}

// 3. prepare() уже дождался предыдущего кадра; обновляем uniform и записываем рисование тора.
void render(const graphics::internal::FrameData& fd) {
    if (fd.command_buffer == VK_NULL_HANDLE) return;
    auto& context = graphics::internal::context;
    graphics::writeBuffer(uniform_buffer, &uniforms, sizeof(uniforms));
    vkResetCommandBuffer(fd.command_buffer, 0);
    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(fd.command_buffer, &begin_info);
    VkClearValue clear_values[2] = {};
    clear_values[0].color = {{0.06f, 0.07f, 0.09f, 1.0f}};
    clear_values[1].depthStencil = {1.0f, 0};
    const VkRenderPassBeginInfo render_pass_info = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = {.extent = context.swapchain_extent},
        .clearValueCount = 2,
        .pClearValues = clear_values,
    };
    vkCmdBeginRenderPass(fd.command_buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport = {
        .width = float(context.swapchain_extent.width),
        .height = float(context.swapchain_extent.height),
        .minDepth = 0.0f, .maxDepth = 1.0f,
    };
    const VkRect2D scissor = {.extent = context.swapchain_extent};
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    // Выбираем запись объекта в динамическом буфере: для единственного тора индекс равен 0.
    const uint32_t object_index = 0;
    const uint32_t dynamic_offset = uint32_t(object_index * uniform_stride);
    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                            0, 1, &descriptor_set, 1, &dynamic_offset);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.buffer, &offset);
    vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

// 4. Освобождаем ресурсы только после завершения работы видеокарты.
void shutdown() {
    auto& context = graphics::internal::context;
    vkQueueWaitIdle(context.graphics_queue);
    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, descriptor_layout, nullptr);
    graphics::destroyTexture(texture);
    graphics::destroyBuffer(uniform_buffer);
    graphics::destroyBuffer(vertex_buffer);
    graphics::destroyBuffer(index_buffer);
}

} // namespace application
