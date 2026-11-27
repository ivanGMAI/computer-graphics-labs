#include "application.hpp"

#include <cstddef>
#include <imgui.h>

#include "geometry.hpp"
#include "graphics.hpp"
#include "math.hpp"

namespace application {
namespace {

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;
uint32_t index_count = 0;

bool perspective_projection = true;
math::Vec3 position = {0.0f, 0.0f, 0.0f};
math::Vec3 rotation = {0.0f, 0.0f, 0.0f};
float scale = 1.0f;
math::Mat4 mvp;

// Собирает матрицу модели: масштаб, повороты и перенос тора из локальных координат в мировые.
math::Mat4 modelMatrix() {
	return math::translation(position) *
	       math::rotationX(math::radians(rotation.x)) *
	       math::rotationY(math::radians(rotation.y)) *
	       math::rotationZ(math::radians(rotation.z)) *
	       math::scaling({scale, scale, scale});
}

// Рассчитывает камеру и проекцию, объединяя их с матрицей модели в итоговую матрицу MVP.
void updateMatrices() {
	const auto& extent = graphics::internal::context.swapchain_extent;
	const float aspect = float(extent.width) / float(extent.height);
	const math::Mat4 view = math::lookAt({3.0f, 3.0f, 5.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
	const math::Mat4 projection = perspective_projection
	    ? math::perspective(math::radians(60.0f), aspect, 0.1f, 100.0f)
	    : math::orthographic(3.5f, aspect, 0.1f, 100.0f);
	mvp = projection * view * modelMatrix();
}

// Строит тор и записывает координаты вершин и индексы треугольников в буферы для видеокарты.
bool createMesh() {
	const geometry::Mesh mesh = geometry::makeTorus(1.0f, 0.4f, 32, 16);
	const size_t vertex_size = mesh.vertices.size() * sizeof(geometry::Vertex);
	const size_t index_size = mesh.indices.size() * sizeof(uint32_t);
	if (!graphics::createHostVisibleBuffer(vertex_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
	    !graphics::createHostVisibleBuffer(index_size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer)) {
		return false;
	}
	graphics::writeBuffer(vertex_buffer, mesh.vertices.data(), vertex_size);
	graphics::writeBuffer(index_buffer, mesh.indices.data(), index_size);
	index_count = uint32_t(mesh.indices.size());
	return true;
}

// Загружает шейдеры и создаёт конвейер — настройки рисования треугольников с проверкой глубины.
bool createPipeline() {
	auto& context = graphics::internal::context;

	const VkPushConstantRange constants = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
		.offset = 0,
		.size = sizeof(math::Mat4),
	};
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &constants,
	};
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
		return false;
	}

	const VkShaderModule vertex_shader = graphics::loadShaderModule("shaders/figure.vert.spv");
	const VkShaderModule fragment_shader = graphics::loadShaderModule("shaders/figure.frag.spv");
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		return false;
	}

	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(geometry::Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription attribute = {
		.location = 0,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(geometry::Vertex, position),
	};
	const graphics::PipelineDescription description = {
		.vertex_shader = vertex_shader,
		.fragment_shader = fragment_shader,
		.layout = pipeline_layout,
		.vertex_binding = &binding,
		.vertex_attributes = &attribute,
		.vertex_attribute_count = 1,
	};
	pipeline = graphics::createGraphicsPipeline(description);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	return pipeline != VK_NULL_HANDLE;
}

}

// 1. initialize — один раз перед главным циклом подготавливает геометрию и конвейер.
bool initialize() {
	// Сначала создаём буферы тора, затем настройки рисования; при ошибке освобождаем ресурсы.
	if (!createMesh() || !createPipeline()) {

		shutdown();
		return false;
	}
	return true;
}

// 2. update — каждый кадр обрабатывает меню и пересчитывает преобразования сцены.
void update([[maybe_unused]] double time) {
	// ImGui показывает меню. Элементы записывают выбранные значения в переменные по адресу (&).
	ImGui::Begin("Lab 1: Torus");
	// Включено — перспективная проекция, выключено — ортографическая.
	ImGui::Checkbox("Perspective", &perspective_projection);
	// Position и Rotation задают перенос и повороты по X, Y, Z; Scale меняет размер всего тора.
	ImGui::DragFloat3("Position", &position.x, 0.01f);
	ImGui::DragFloat3("Rotation", &rotation.x, 0.5f, -360.0f, 360.0f);
	ImGui::SliderFloat("Scale", &scale, 0.1f, 3.0f);
	if (ImGui::Button("Reset")) {
		position = {0.0f, 0.0f, 0.0f};
		rotation = {0.0f, 0.0f, 0.0f};
		scale = 1.0f;
	}
	ImGui::End();
	// По настройкам считаем model (преобразования тора), view (взгляд камеры),
	// projection (проекция на экран). Матрица MVP = projection * view * model.
	updateMatrices();
}

// 3. render — записывает команды для рисования текущего кадра; стартовый код затем отправляет их GPU.
void render(const graphics::internal::FrameData& fd) {
	// fd содержит данные кадра. Если стартовый код не подготовил список команд, пропускаем кадр.
	if (fd.command_buffer == VK_NULL_HANDLE) {
		return;
	}
	auto& context = graphics::internal::context;
	// Удаляем предыдущие команды и начинаем записывать новый список инструкций для видеокарты.
	vkResetCommandBuffer(fd.command_buffer, 0);
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

	// Задаём очистку изображения цветом фона, а глубины — значением 1 (дальняя граница).
	// Проверка глубины позволяет ближним частям тора закрывать дальние.
	VkClearValue clear_values[2] = {};
	clear_values[0].color = {{0.10f, 0.10f, 0.13f, 1.0f}};
	clear_values[1].depthStencil = {1.0f, 0};
	// Начинаем проход рисования в изображения цвета и глубины, связанные через framebuffer.
	const VkRenderPassBeginInfo render_pass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {.extent = context.swapchain_extent},
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

	// Viewport переводит координаты после проекции в пиксели; scissor ограничивает область рисования.
	// Оба охватывают всё окно.
	const VkViewport viewport = {
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = {.extent = context.swapchain_extent};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	// Выбираем конвейер: какие шейдеры запускать и как рисовать треугольники.
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	// Подключаем буферы: один хранит координаты, второй — номера вершин по три на треугольник.
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

	// Передаём матрицу  прямо через команды (push constants),.
	// Вершинный шейдер умножит на неё координаты каждой вершины.
	vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(mvp), &mvp);
	// Записываем рисование одного экземпляра тора по всем индексам треугольников.
	vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);

	// Завершаем проход и запись команд; отправку видеокарте и показ кадра выполнит стартовый код.
	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);

}

// 4. shutdown — при закрытии освобождает ресурсы, созданные для тора.
void shutdown() {
	auto& context = graphics::internal::context;
	// Ждём завершения работы видеокарты, чтобы не удалить используемую ею память.
	vkQueueWaitIdle(context.graphics_queue);
	// Освобождаем буферы с координатами и индексами, включая выделенную для них память.
	graphics::destroyBuffer(vertex_buffer);
	graphics::destroyBuffer(index_buffer);
	// Удаляем конвейер и описание передаваемых ему данных; базовый Vulkan уничтожается стартовым кодом.
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
}

}
