#pragma once

#include <cstddef>
#include <cstdint>

#include <vulkan/vulkan_core.h>

#include <vk_mem_alloc.h>

namespace graphics {

// Буфер в памяти, доступной и CPU, и GPU. Память постоянно отображена (mapped),
// поэтому данные записываются обычным memcpy без vkMapMemory/vkUnmapMemory на каждый кадр.
struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr;
};

bool createHostVisibleBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& buffer);
void writeBuffer(const Buffer& buffer, const void* data, size_t size);
void destroyBuffer(Buffer& buffer);

// Загружает SPIR-V, скомпилированный glslc (путь относительно корня проекта).
VkShaderModule loadShaderModule(const char* path);

struct PipelineDescription {
	VkShaderModule vertex_shader;
	VkShaderModule fragment_shader;
	VkPipelineLayout layout;

	const VkVertexInputBindingDescription* vertex_binding;
	const VkVertexInputAttributeDescription* vertex_attributes;
	uint32_t vertex_attribute_count;
	// Ненулевой формат включает depth-only dynamic rendering.
	VkFormat shadow_format = VK_FORMAT_UNDEFINED;
};

// Графический конвейер для основного прохода рендера стартового кода (context.render_pass).
// Viewport и scissor динамические, поэтому при изменении размера окна конвейер не пересоздаётся.
VkPipeline createGraphicsPipeline(const PipelineDescription& description);

// Геометрия в памяти GPU; данные поступают через временный staging-буфер.
bool createDeviceLocalBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& buffer);

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
};

bool loadTexture(const char* path, Texture& texture);
void destroyTexture(Texture& texture);

} // namespace graphics
