#pragma once

#include <cstdint>
#include <vector>
#include "math.hpp"

namespace geometry {

struct Vertex {
	math::Vec3 position;
	math::Vec3 normal;
	float uv[2];
};

struct Mesh {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
};

Mesh makeTorus(float major_radius, float minor_radius,
               uint32_t ring_segments, uint32_t tube_segments);

} // namespace geometry
