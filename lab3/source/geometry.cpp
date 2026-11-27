#include "geometry.hpp"

#include <cmath>

namespace geometry {

// Строим тор: u идёт вокруг большого кольца, v — вокруг сечения трубки.
Mesh makeTorus(float major_radius, float minor_radius,
               uint32_t ring_segments, uint32_t tube_segments) {
	Mesh mesh;
	for (uint32_t i = 0; i <= ring_segments; ++i) {
		const float u = 2.0f * math::pi * float(i) / float(ring_segments);
		for (uint32_t j = 0; j <= tube_segments; ++j) {
			const float v = 2.0f * math::pi * float(j) / float(tube_segments);
			const float ring = major_radius + minor_radius * std::cos(v);
			mesh.vertices.push_back({{
				ring * std::cos(u),
				minor_radius * std::sin(v),
				ring * std::sin(u),
			}, {std::cos(v) * std::cos(u), std::sin(v), std::cos(v) * std::sin(u)},
			  {float(i) / float(ring_segments), float(j) / float(tube_segments)}});
		}
	}

	// На швах дублируем вершины: одинаковые позиции имеют UV 0 и 1, чтобы текстура не растягивалась.
	auto index = [&](uint32_t i, uint32_t j) {
		return i * (tube_segments + 1) + j;
	};
	for (uint32_t i = 0; i < ring_segments; ++i) {
		for (uint32_t j = 0; j < tube_segments; ++j) {
			const uint32_t a = index(i, j);
			const uint32_t b = index(i, j + 1);
			const uint32_t c = index(i + 1, j + 1);
			const uint32_t d = index(i + 1, j);
			// Каждую клетку сетки делим диагональю на два треугольника.
			mesh.indices.insert(mesh.indices.end(), {a, b, c, a, c, d});
		}
	}
	return mesh;
}

} // namespace geometry
