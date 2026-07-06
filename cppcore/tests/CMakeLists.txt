cmake_minimum_required(VERSION 3.18)
project(caruscore_tests)

# Simple standalone test binary (no external test framework needed)
add_executable(run_tests test_indicators.cpp test_garch.cpp)
target_include_directories(run_tests PRIVATE ../include)
target_compile_options(run_tests PRIVATE -O2 -march=native -Wall)
target_link_libraries(run_tests PRIVATE ${CMAKE_DL_LIBS})
