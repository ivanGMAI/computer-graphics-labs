#!/usr/bin/env bash
set -euo pipefail

# Лабу можно указать номером (2), папкой (lab2) или путём к её файлу (lab2/source/main.cpp) —
# последний вариант использует кнопка запуска в VS Code.
case "${1:-}" in
    1|lab1|lab1/*) lab=lab1 ;;
    2|lab2|lab2/*) lab=lab2 ;;
    3|lab3|lab3/*) lab=lab3 ;;
    4|lab4|lab4/*) lab=lab4 ;;
    *) echo "Использование: $0 {1|2|3|4|путь к файлу лабы} [--build-only]" >&2; exit 2 ;;
esac
if [[ $# -gt 2 || ( $# -eq 2 && "$2" != "--build-only" ) ]]; then
    echo "Второй аргумент может быть только --build-only" >&2
    exit 2
fi
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root/$lab"
cmake --preset debug
cmake --build build-debug --parallel "${CG_BUILD_JOBS:-2}"
if [[ "${2:-}" != "--build-only" ]]; then
    exec ./build-debug/vulkan-starter-app
fi
