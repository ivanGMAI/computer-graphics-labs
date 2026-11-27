#pragma once

#include "graphics_internal.hpp"

namespace application {

bool initialize();
void shutdown();

void update();
void render(const graphics::internal::FrameData& fd);

} // namespace application