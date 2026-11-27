#pragma once

#include <cmath>

// Минимальная линейная алгебра для лабораторной: 3D-векторы и матрицы 4x4.
//
// Соглашения:
// - мировая и видовая системы координат правые, камера смотрит вдоль -Z, ось Y вверх;
// - матрица применяется к вектору-столбцу справа: v' = M * v,
//   поэтому в произведении A * B сначала применяется B, потом A;
// - матрица хранится по столбцам (column-major), как mat4 в GLSL,
//   поэтому её можно копировать в uniform-буфер и push constants без транспонирования;
// - пространство отсечения Vulkan: X вправо, Y ВНИЗ, глубина Z в [0, 1]
//   (в OpenGL Y вверх и Z в [-1, 1]), это учтено в матрицах проекции.

namespace math {

constexpr float pi = 3.14159265358979323846f;

inline float radians(float degrees) {
	return degrees * pi / 180.0f;
}

struct Vec3 {
	float x, y, z;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }

inline float dot(Vec3 a, Vec3 b) {
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(Vec3 a, Vec3 b) {
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

inline Vec3 normalize(Vec3 v) {
	return v * (1.0f / std::sqrt(dot(v, v)));
}

struct Mat4 {
	float m[16]; // элемент (строка r, столбец c) хранится в m[c * 4 + r]

	float& at(int row, int column) { return m[column * 4 + row]; }
	float at(int row, int column) const { return m[column * 4 + row]; }
};

inline Mat4 identity() {
	Mat4 result = {};
	for (int i = 0; i < 4; ++i) {
		result.at(i, i) = 1.0f;
	}
	return result;
}

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
	Mat4 result = {};
	for (int row = 0; row < 4; ++row) {
		for (int column = 0; column < 4; ++column) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.at(row, k) * b.at(k, column);
			}
			result.at(row, column) = sum;
		}
	}
	return result;
}

// Перенос: последний столбец (tx, ty, tz) прибавляется к точке, у которой w = 1.
inline Mat4 translation(Vec3 t) {
	Mat4 result = identity();
	result.at(0, 3) = t.x;
	result.at(1, 3) = t.y;
	result.at(2, 3) = t.z;
	return result;
}

// Растяжение вдоль осей локальной системы координат.
inline Mat4 scaling(Vec3 s) {
	Mat4 result = identity();
	result.at(0, 0) = s.x;
	result.at(1, 1) = s.y;
	result.at(2, 2) = s.z;
	return result;
}

// Повороты на угол (в радианах) против часовой стрелки, если смотреть с конца оси на начало.
inline Mat4 rotationX(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 result = identity();
	result.at(1, 1) = c; result.at(1, 2) = -s;
	result.at(2, 1) = s; result.at(2, 2) = c;
	return result;
}

inline Mat4 rotationY(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 result = identity();
	result.at(0, 0) = c;  result.at(0, 2) = s;
	result.at(2, 0) = -s; result.at(2, 2) = c;
	return result;
}

inline Mat4 rotationZ(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 result = identity();
	result.at(0, 0) = c; result.at(0, 1) = -s;
	result.at(1, 0) = s; result.at(1, 1) = c;
	return result;
}

// Матрица вида: переводит мировые координаты в систему камеры,
// где камера в начале координат, смотрит вдоль -Z, а Y — «вверх» на экране.
// Строки — базис камеры (right, up, -forward), последний столбец переносит eye в начало координат.
inline Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 world_up) {
	const Vec3 forward = normalize(target - eye);
	const Vec3 right = normalize(cross(forward, world_up));
	const Vec3 up = cross(right, forward);

	Mat4 result = identity();
	result.at(0, 0) = right.x;    result.at(0, 1) = right.y;    result.at(0, 2) = right.z;
	result.at(1, 0) = up.x;       result.at(1, 1) = up.y;       result.at(1, 2) = up.z;
	result.at(2, 0) = -forward.x; result.at(2, 1) = -forward.y; result.at(2, 2) = -forward.z;
	result.at(0, 3) = -dot(right, eye);
	result.at(1, 3) = -dot(up, eye);
	result.at(2, 3) = dot(forward, eye);
	return result;
}

// Перспективная проекция для Vulkan.
// fov_y — вертикальный угол обзора, aspect = ширина / высота.
// Точка видового пространства (x, y, z) с z в [-far, -near] переходит в clip space так, что
// после деления на w = -z: x, y в [-1, 1], глубина в [0, 1] (near -> 0, far -> 1).
// Деление на -z и даёт эффект перспективы: дальние объекты меньше.
inline Mat4 perspective(float fov_y, float aspect, float near_plane, float far_plane) {
	const float f = 1.0f / std::tan(fov_y * 0.5f);

	Mat4 result = {};
	result.at(0, 0) = f / aspect;
	result.at(1, 1) = -f; // минус: в Vulkan ось Y в clip space направлена вниз
	result.at(2, 2) = far_plane / (near_plane - far_plane);
	result.at(2, 3) = near_plane * far_plane / (near_plane - far_plane);
	result.at(3, 2) = -1.0f; // w_clip = -z_view
	return result;
}

// Ортографическая проекция для Vulkan: параллельный перенос и масштаб без деления на глубину,
// поэтому размер объекта на экране не зависит от расстояния до камеры.
// Видимый объём — прямоугольный параллелепипед [-h*aspect, h*aspect] x [-h, h] x [-far, -near].
inline Mat4 orthographic(float half_height, float aspect, float near_plane, float far_plane) {
	Mat4 result = identity();
	result.at(0, 0) = 1.0f / (half_height * aspect);
	result.at(1, 1) = -1.0f / half_height; // минус: ось Y в Vulkan вниз
	result.at(2, 2) = 1.0f / (near_plane - far_plane);
	result.at(2, 3) = near_plane / (near_plane - far_plane);
	return result;
}

} // namespace math
