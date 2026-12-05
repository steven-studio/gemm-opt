# GemmOpt/DynamicBounds.h is compiled with the tool: it reads a record (generalized-gemm-nest)
# and asks the solver, and no library a backend links needs either.
add_executable(gemm-opt gemm-opt.cpp "${PROJECT_SOURCE_DIR}/lib/GemmOpt/DynamicBounds.cpp")
target_link_libraries(gemm-opt PRIVATE
  generalized-gemm-nest generalized-gemm-z3 gemm-opt-core gemm-opt-backend-records
  MLIRAffineDialect MLIRArithDialect MLIRControlFlowDialect MLIRFuncDialect
  MLIRLLVMDialect MLIRMemRefDialect MLIRSCFDialect MLIRParser MLIRDLTIDialect)
target_compile_options(gemm-opt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(gemm-opt PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
