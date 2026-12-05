# GemmOpt/DynamicBounds.h is compiled with the tool: it reads a record (generalized-gemm-nest)
# and asks the solver, and no library a backend links needs either.
#
# The rule fast path (GemmOpt/RuleFastPathMatcher.h) is compiled with the tool as well: the
# rule table, which gemm-rule-verifier compiles too, and the matcher, which includes the
# certificate the build's gate writes (GemmOpt/VerifiedRules.inc, in the build tree).
add_executable(gemm-opt gemm-opt.cpp
  "${PROJECT_SOURCE_DIR}/lib/GemmOpt/DynamicBounds.cpp"
  "${PROJECT_SOURCE_DIR}/lib/GemmOpt/RuleFastPathMatcher.cpp"
  "${PROJECT_SOURCE_DIR}/lib/GemmOpt/RewriteRuleTable.cpp")
target_include_directories(gemm-opt PRIVATE "${GEMM_OPT_RULE_CERTIFICATE_DIR}")
set_source_files_properties("${PROJECT_SOURCE_DIR}/lib/GemmOpt/RuleFastPathMatcher.cpp" PROPERTIES
  OBJECT_DEPENDS "${GEMM_OPT_RULE_CERTIFICATE}")
target_link_libraries(gemm-opt PRIVATE
  generalized-gemm-nest generalized-gemm-z3 gemm-opt-core gemm-opt-backend-records
  MLIRAffineDialect MLIRArithDialect MLIRControlFlowDialect MLIRFuncDialect
  MLIRLLVMDialect MLIRMemRefDialect MLIRSCFDialect MLIRParser MLIRDLTIDialect)
target_compile_options(gemm-opt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(gemm-opt PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# The rule gate (tools/rule-verifier/CMakeLists.txt): no file of gemm-opt is compiled before
# gemm-rule-verifier has found every rule of the table VERIFIED, and without the certificate
# that run writes the matcher does not compile.
add_dependencies(gemm-opt gemm-rule-gate)
