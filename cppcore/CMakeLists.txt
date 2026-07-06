cmake_minimum_required(VERSION 3.18)
project(caruscore VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Build type ────────────────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ── Compiler flags: O3 + native SIMD + OpenMP ─────────────────────────────────
add_compile_options(
  -O3
  -march=native        # AVX2/NEON/SSE4.2 auto-selected
  -funroll-loops
  -ffast-math
  -Wall
  -Wextra
)

find_package(OpenMP)

# ── Python / pybind11 ─────────────────────────────────────────────────────────
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

# Try system pybind11 first; fallback to pip-installed
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  message(STATUS "pybind11 not found via CMake; trying Python import path")
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(PYBIND11_CMAKE_DIR)
    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
    find_package(pybind11 CONFIG REQUIRED)
  else()
    message(FATAL_ERROR
      "pybind11 not found. Install it:\n"
      "  pip install pybind11\n"
      "or:\n"
      "  sudo apt install python3-pybind11"
    )
  endif()
endif()

# ── C++ compute sources ───────────────────────────────────────────────────────
set(CARUS_SOURCES
  src/garch.cpp
  src/orderflow.cpp
  bindings/pybind_module.cpp
)

# ── pybind11 shared library ───────────────────────────────────────────────────
pybind11_add_module(caruscore ${CARUS_SOURCES})

target_include_directories(caruscore PRIVATE include)

# indicators.hpp is header-only — no separate .cpp needed

if(OpenMP_CXX_FOUND)
  target_link_libraries(caruscore PRIVATE OpenMP::OpenMP_CXX)
  message(STATUS "OpenMP enabled — parallel multi-symbol processing active")
else()
  message(WARNING "OpenMP not found — single-threaded indicator computation")
endif()

target_compile_definitions(caruscore PRIVATE
  VERSION_INFO="${PROJECT_VERSION}"
)

# ── Install: copy .so into src/ so Python can import it directly ───────────────
install(TARGETS caruscore
  LIBRARY DESTINATION ${CMAKE_SOURCE_DIR}/../src
)

# ── Unit tests ────────────────────────────────────────────────────────────────
option(BUILD_TESTS "Build C++ unit tests" ON)
if(BUILD_TESTS)
  add_subdirectory(tests EXCLUDE_FROM_ALL)
endif()

message(STATUS "caruscore ${PROJECT_VERSION} configured")
message(STATUS "  Python: ${Python3_VERSION} @ ${Python3_EXECUTABLE}")
message(STATUS "  Build:  ${CMAKE_BUILD_TYPE}")
message(STATUS "  Flags:  -O3 -march=native -funroll-loops")
