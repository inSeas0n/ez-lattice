cmake_minimum_required(VERSION 3.20)
project(ez_lattice VERSION 1.0.0 LANGUAGES CXX)

option(EZ_LATTICE_BUILD_TESTS "Build C++20 unit and cross-ISA parity tests" ON)
option(EZ_LATTICE_BUILD_PYTHON "Build nanobind Python extension" OFF)
set(EZ_LATTICE_SIMD_ISA "AUTO" CACHE STRING "Target SIMD ISA: AUTO, AVX512, AVX2, SCALAR")

add_library(ez_lattice INTERFACE)
add_library(ez_lattice::ez_lattice ALIAS ez_lattice)
target_compile_features(ez_lattice INTERFACE cxx_std_20)
target_compile_options(ez_lattice INTERFACE
    $<$<CXX_COMPILER_ID:MSVC>:/fp:precise>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-ffp-contract=off>
)
target_include_directories(ez_lattice INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

function(ez_lattice_apply_simd target_name isa_mode)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /EHsc /fp:precise)
        if(isa_mode STREQUAL "AVX512")
            target_compile_options(${target_name} PRIVATE /arch:AVX512)
        elseif(isa_mode STREQUAL "AVX2" OR isa_mode STREQUAL "AUTO")
            target_compile_options(${target_name} PRIVATE /arch:AVX2)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
        if(isa_mode STREQUAL "AVX512")
            target_compile_options(${target_name} PRIVATE -mavx512f -mavx512bw -mavx512vl -mavx512vbmi -mgfni)
        elseif(isa_mode STREQUAL "AVX2" OR isa_mode STREQUAL "AUTO")
            target_compile_options(${target_name} PRIVATE -mavx2)
        endif()
    endif()
endfunction()

if(EZ_LATTICE_BUILD_TESTS)
    enable_testing()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/test_ez_lattice.cpp")
        add_executable(test_ez_lattice_scalar tests/cpp/test_ez_lattice.cpp)
        target_link_libraries(test_ez_lattice_scalar PRIVATE ez_lattice)
        ez_lattice_apply_simd(test_ez_lattice_scalar "SCALAR")
        add_test(NAME cpp_scalar COMMAND test_ez_lattice_scalar)

        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
            add_executable(test_ez_lattice_avx2 tests/cpp/test_ez_lattice.cpp)
            target_link_libraries(test_ez_lattice_avx2 PRIVATE ez_lattice)
            ez_lattice_apply_simd(test_ez_lattice_avx2 "AVX2")
            add_test(NAME cpp_avx2 COMMAND test_ez_lattice_avx2)

            if(EZ_LATTICE_SIMD_ISA STREQUAL "AVX512" OR EZ_LATTICE_SIMD_ISA STREQUAL "AUTO")
                add_executable(test_ez_lattice_avx512 tests/cpp/test_ez_lattice.cpp)
                target_link_libraries(test_ez_lattice_avx512 PRIVATE ez_lattice)
                ez_lattice_apply_simd(test_ez_lattice_avx512 "AVX512")
                add_test(NAME cpp_avx512 COMMAND test_ez_lattice_avx512)
            endif()
        endif()
    endif()
endif()

if(EZ_LATTICE_BUILD_PYTHON)
    find_package(Python 3.14 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE _nb_rc
    )
    if(NOT _nb_rc EQUAL 0)
        message(FATAL_ERROR "Failed to locate nanobind CMake dir via ${Python_EXECUTABLE} -m nanobind --cmake_dir")
    endif()
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_ez_lattice_ext NB_STATIC python/bindings.cpp)
    target_link_libraries(_ez_lattice_ext PRIVATE ez_lattice)
    ez_lattice_apply_simd(_ez_lattice_ext "${EZ_LATTICE_SIMD_ISA}")
    install(TARGETS _ez_lattice_ext LIBRARY DESTINATION ez_lattice)
endif()
