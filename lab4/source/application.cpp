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

// Один набор данных для сцены, камеры и единственного направленного света.
// vec4-поля обеспечивают ту же раскладку std140, что и в шейдерах.
struct alignas(16) Uniforms {
    math::Mat4 model;
    math::Mat4 view_projection;
    math::Mat4 light_view_projection;
    float camera_position[4];
    float light_direction[4];
    float light_color_intensity[4];
    float ambient_color_intensity[4];
    float specular_shininess[4];
};
static_assert(sizeof(Uniforms) == 272);
static_assert(offsetof(Uniforms, camera_position) == 192);
static_assert(offsetof(Uniforms, specular_shininess) == 256);
static_assert(offsetof(Uniforms, light_view_projection) == 128);

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;
graphics::Buffer uniform_buffer;
graphics::Texture texture;
graphics::Texture shadow_map;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
VkFormat shadow_format = VK_FORMAT_UNDEFINED;
constexpr uint32_t shadow_size = 1024;
bool shadow_initialized = false;
float shadow_coverage = 7.0f;
float depth_bias = 1.25f;
float slope_bias = 1.75f;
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
// Свет падает сбоку, а не из-за камеры, поэтому тень ложится справа от тора и не прячется за ним.
float light_direction[3] = {1.0f, -0.8f, 0.0f};
float light_color[3] = {1.0f, 1.0f, 1.0f};
float light_intensity = 1.5f;
float ambient_color[3] = {1.0f, 1.0f, 1.0f};
float ambient_intensity = 0.05f;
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
    const math::Vec3 light_up = std::abs(direction.y) > 0.99f
        ? math::Vec3{0.0f, 0.0f, 1.0f} : math::Vec3{0.0f, 1.0f, 0.0f};
    uniforms.light_view_projection = math::orthographic(shadow_coverage, 0.1f, 30.0f)
        * math::lookAt(direction * -12.0f, {0.0f, 0.0f, 0.0f}, light_up);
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

// Карта глубины используется как attachment первого прохода и текстура второго.
bool createShadowMap() {
    auto& context = graphics::internal::context;
    for (VkFormat format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties properties;
        vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &properties);
        const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((properties.optimalTilingFeatures & required) == required) { shadow_format = format; break; }
    }
    if (shadow_format == VK_FORMAT_UNDEFINED) return false;
    const VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = shadow_format,
        .extent = {shadow_size, shadow_size, 1},
        .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VmaAllocationCreateInfo allocation_info = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };
    if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
        &shadow_map.image, &shadow_map.allocation, nullptr) != VK_SUCCESS) return false;
    const VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = shadow_map.image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = shadow_format,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    const VkSamplerCreateInfo sampler_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable = VK_TRUE, .compareOp = VK_COMPARE_OP_LESS,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };
    return vkCreateImageView(context.device, &view_info, nullptr, &shadow_map.view) == VK_SUCCESS &&
           vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_map.sampler) == VK_SUCCESS;
}

// Одна геометрия используется обоими проходами; смещение единственной записи равно нулю.
void drawScene(VkCommandBuffer command) {
    const uint32_t dynamic_offset = 0;
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                            0, 1, &descriptor_set, 1, &dynamic_offset);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(command, 0, 1, &vertex_buffer.buffer, &offset);
    vkCmdBindIndexBuffer(command, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(command, index_count, 1, 0, 0, 0);
}

void renderShadow(VkCommandBuffer command) {
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = shadow_initialized ? VkAccessFlags(VK_ACCESS_SHADER_READ_BIT) : 0u,
        .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout = shadow_initialized ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = shadow_map.image,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(command,
        shadow_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &barrier);
    const VkRenderingAttachmentInfo depth_attachment = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = shadow_map.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {1.0f, 0}},
    };
    const VkRenderingInfo rendering_info = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {.extent = {shadow_size, shadow_size}},
        .layerCount = 1,
        .pDepthAttachment = &depth_attachment,
    };
    vkCmdBeginRendering(command, &rendering_info);
    const VkViewport viewport = {0, 0, float(shadow_size), float(shadow_size), 0, 1};
    const VkRect2D scissor = {.extent = {shadow_size, shadow_size}};
    vkCmdSetViewport(command, 0, 1, &viewport);
    vkCmdSetScissor(command, 0, 1, &scissor);
    vkCmdSetDepthBias(command, depth_bias, 0.0f, slope_bias);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
    drawScene(command);
    vkCmdEndRendering(command);
    // Запись depth attachment должна завершиться до сравнения глубины во фрагментном шейдере.
    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(command,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    shadow_initialized = true;
}

bool createMesh() {
    geometry::Mesh mesh = geometry::makeTorus(1.0f, 0.4f, 32, 16);
    // Пол под тором: та же текстура и единая модель, два дополнительных треугольника.
    const uint32_t base = uint32_t(mesh.vertices.size());
    mesh.vertices.insert(mesh.vertices.end(), {
        {{-4.0f, -1.2f, -4.0f}, {0, 1, 0}, {0, 0}},
        {{ 4.0f, -1.2f, -4.0f}, {0, 1, 0}, {1, 0}},
        {{ 4.0f, -1.2f,  4.0f}, {0, 1, 0}, {1, 1}},
        {{-4.0f, -1.2f,  4.0f}, {0, 1, 0}, {0, 1}},
    });
    mesh.indices.insert(mesh.indices.end(), {base, base + 2, base + 1, base, base + 3, base + 2});
    const size_t vertex_size = mesh.vertices.size() * sizeof(geometry::Vertex);
    const size_t index_size = mesh.indices.size() * sizeof(uint32_t);
    // Staging-буферы временные; итоговая геометрия находится в DEVICE_LOCAL памяти.
    if (!graphics::createDeviceLocalBuffer(mesh.vertices.data(), vertex_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
        !graphics::createDeviceLocalBuffer(mesh.indices.data(), index_size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer)) return false;
    index_count = uint32_t(mesh.indices.size());
    return true;
}

// Один набор: динамический uniform, альбедо и карта теней.
bool createDescriptors() {
    auto& context = graphics::internal::context;
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(context.physical_device, &properties);
    const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
    uniform_stride = (sizeof(Uniforms) + alignment - 1) / alignment * alignment;
    // Тор и пол объединены в одну модель: массив содержит одну выровненную запись.
    if (!graphics::createHostVisibleBuffer(uniform_stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, uniform_buffer)) return false;
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    const VkDescriptorSetLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr, &descriptor_layout) != VK_SUCCESS) return false;
    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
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
    const VkDescriptorImageInfo shadow_info = {shadow_map.sampler, shadow_map.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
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
    VkWriteDescriptorSet shadow_write = writes[1];
    shadow_write.dstBinding = 2;
    shadow_write.pImageInfo = &shadow_info;
    vkUpdateDescriptorSets(context.device, 2, writes, 0, nullptr);
    vkUpdateDescriptorSets(context.device, 1, &shadow_write, 0, nullptr);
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
    const VkShaderModule shadow_shader = graphics::loadShaderModule("shaders/shadow.vert.spv");
    if (shadow_shader == VK_NULL_HANDLE) return false;
    graphics::PipelineDescription shadow_description = description;
    shadow_description.vertex_shader = shadow_shader;
    shadow_description.fragment_shader = VK_NULL_HANDLE;
    shadow_description.vertex_attribute_count = 1;
    shadow_description.shadow_format = shadow_format;
    shadow_pipeline = graphics::createGraphicsPipeline(shadow_description);
    vkDestroyShaderModule(context.device, shadow_shader, nullptr);
    return pipeline != VK_NULL_HANDLE && shadow_pipeline != VK_NULL_HANDLE;
}

} // namespace

// 1. Подготавливаем геометрию, данные сцены и конвейер.
bool initialize() {
    if (!createMesh() || !graphics::loadTexture("textures/torus.png", texture) ||
        !createShadowMap() || !createDescriptors() || !createPipeline()) {
        std::cerr << "Failed to initialize lab 4 resources\n";
        shutdown();
        return false;
    }
    return true;
}

// 2. Все параметры базового задания меняются через ImGui; анимации и дополнительных источников нет.
void update() {
    // Панель прижата к левому краю, чтобы не закрывать тень; Once перекрывает позицию из imgui.ini.
    ImGui::SetNextWindowPos({10.0f, 10.0f}, ImGuiCond_Once);
    ImGui::SetNextWindowSize({390.0f, 0.0f}, ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab 4: Shadow mapping");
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
    if (ImGui::CollapsingHeader("Shadow map", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Coverage side", &shadow_coverage, 2.0f, 20.0f);
        ImGui::SliderFloat("Depth bias", &depth_bias, 0.0f, 10.0f);
        ImGui::SliderFloat("Slope bias", &slope_bias, 0.0f, 5.0f);
    }
    ImGui::End();
    updateUniforms();
}

// 3. prepare() уже дождался предыдущего кадра; обновляем uniform и записываем два прохода сцены.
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
    renderShadow(fd.command_buffer);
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
    drawScene(fd.command_buffer);
    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

// 4. Освобождаем ресурсы только после завершения работы видеокарты.
void shutdown() {
    auto& context = graphics::internal::context;
    vkQueueWaitIdle(context.graphics_queue);
    vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, descriptor_layout, nullptr);
    graphics::destroyTexture(shadow_map);
    graphics::destroyTexture(texture);
    graphics::destroyBuffer(uniform_buffer);
    graphics::destroyBuffer(vertex_buffer);
    graphics::destroyBuffer(index_buffer);
}

} // namespace application
