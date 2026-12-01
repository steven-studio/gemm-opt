cmake_minimum_required(VERSION 3.20)

# ---------------------------------------------------------------------------
# gemm-opt-mlir: Generalized GEMM recognition and middle-end analysis for MLIR.
#
# It recognizes multiply-accumulate loop nests (affine.for, scf.for, scf.while),
# proves what it claims about them, and writes one verified record per loop
# nest (`gemm-opt --nest-records`). A backend, such as systolic-mlir, reads
# those records and does the lowering; nothing here knows any hardware.
#
#   cmake -G Ninja -S . -B build \
#     -DLLVM_DIR=$LLVM_BUILD/lib/cmake/llvm \
#     -DMLIR_DIR=$LLVM_BUILD/lib/cmake/mlir \
#     -DCMAKE_BUILD_TYPE=Release
#   ninja -C build check-gemm-opt
#
# Options:
#   GEMM_OPT_ENABLE_TESTS (ON)   The lit suites, the research tests and their oracles. They
#                                are the only users of Python: with OFF no interpreter is
#                                looked for, no test is registered, and `ninja` builds
#                                gemm-opt and the backend layer alone.
#   GEMM_OPT_ENABLE_CUDA (OFF)   The triton target's host shim (lib/Backend), on the CUDA
#                                driver API.
# ---------------------------------------------------------------------------

project(gemm-opt-mlir LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
option(GEMM_OPT_ENABLE_TESTS "Build and register the tests (the only users of Python)" ON)
option(GEMM_OPT_ENABLE_CUDA "Build the triton target's host shim on the CUDA driver API" OFF)

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)
if(GEMM_OPT_ENABLE_TESTS)
  enable_testing()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
else()
  # The research directories below define the libraries gemm-opt links and, next to them,
  # their own tests. Without tests they are added for the libraries only: nothing of theirs
  # is built unless gemm-opt needs it, and their add_test calls register nothing.
  macro(add_test)
  endmacro()
  macro(set_tests_properties)
  endmacro()
endif()
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR} (LLVM ${LLVM_PACKAGE_VERSION})")
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")

# The shared libraries: the nest binding, the affine GEMM recognizer and the
# record gate (lib/GemmOpt).
add_subdirectory(lib)

# The research analyses and their drivers, unit tests, oracles and lit suites.
# Each of these directories is also a standalone CMake project; added from
# here, every library is defined once (by the first project that needs it).
# Their drivers stay in their own binary directories, where their lit suites
# look for them.
if(GEMM_OPT_ENABLE_TESTS)
  add_subdirectory(research/polynomial-summation-mlir)
  add_subdirectory(research/polynomial-termination)
  add_subdirectory(research/generalized-gemm)
else()
  add_subdirectory(research/generalized-gemm EXCLUDE_FROM_ALL)
endif()

# The backend layer: the contract, the interface of a backend, and the targets
# (lib/Backend). After the research directories, whose libraries the gate links.
add_subdirectory(lib/Backend)

# gemm-opt, the command-line tool (build/bin/gemm-opt).
add_subdirectory(tools)
# The lit suites: gemm-opt's own and the research ones (check-gemm-opt).
if(GEMM_OPT_ENABLE_TESTS)
  add_subdirectory(test)
endif()
