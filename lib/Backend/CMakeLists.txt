# The backend layer (include/GemmOpt/Backend): the contract a backend is told of a verified
# nest, the interface of a backend, and the three targets of `gemm-opt --target`.
#
#   gemm-opt-backend          The contract, the interface, the targets and the host checks of
#                             the triton target. The standard library only: no LLVM, no MLIR,
#                             so a host shim links it alone.
#   gemm-opt-backend-records  A contract from a nest's record (LLVM, MLIR and the gate).
#   gemm-opt-triton-host      The triton target's host shim on the CUDA driver API, with
#                             GEMM_OPT_ENABLE_CUDA.
#
# Nothing here runs or links an interpreter: test/gemm-opt/backend_no_python.test.
add_library(gemm-opt-backend STATIC
  GemmBackend.cpp
  SystolicBackend.cpp
  TritonBackend.cpp
  TritonManifest.cpp
  TritonGuards.cpp
  Sha256.cpp)
target_include_directories(gemm-opt-backend PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_compile_options(gemm-opt-backend PRIVATE -Wall -Wextra -Wpedantic)

add_library(gemm-opt-backend-records STATIC ContractFromRecord.cpp)
target_link_libraries(gemm-opt-backend-records PUBLIC gemm-opt-backend gemm-opt-core)
target_compile_options(gemm-opt-backend-records PRIVATE -Wall -Wextra -Wpedantic)

# The host checks, the CSR layers, the manifest and the three targets' refusals, without a
# device (test/gemm-opt/backend_host.test).
add_executable(gemm-opt-backend-test BackendTest.cpp)
target_link_libraries(gemm-opt-backend-test PRIVATE gemm-opt-backend)
target_compile_options(gemm-opt-backend-test PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(gemm-opt-backend-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if(GEMM_OPT_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(gemm-opt-triton-host STATIC TritonHostShim.cpp)
  target_link_libraries(gemm-opt-triton-host PUBLIC gemm-opt-backend PRIVATE CUDA::cuda_driver)
  # The driver's header is not ours to warn about.
  target_include_directories(gemm-opt-triton-host SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_options(gemm-opt-triton-host PRIVATE -Wall -Wextra -Wpedantic)

  # Runs compiled kernels on the device against the loop nest on the host
  # (test/gemm-opt/backend_triton_device.test).
  add_executable(gemm-opt-triton-host-test TritonHostTest.cpp)
  target_link_libraries(gemm-opt-triton-host-test PRIVATE gemm-opt-triton-host CUDA::cuda_driver)
  target_include_directories(gemm-opt-triton-host-test SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_options(gemm-opt-triton-host-test PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(gemm-opt-triton-host-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
