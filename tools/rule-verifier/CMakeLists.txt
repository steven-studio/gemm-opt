# gemm-rule-verifier: an offline checker of loop rewrite rules (a prototype).
#
# It stands alone: it links Z3 through the C++ API, the way generalized-gemm-z3 does
# (research/generalized-gemm/CMakeLists.txt), and nothing else of this repository. No pass,
# library or test of the compiler depends on it.
#
#   ninja -C build gemm-rule-verifier
#   ninja -C build check-rule-verifier        (the lit tests of test/rule-verifier)
find_path(RULE_VERIFIER_Z3_INCLUDE z3++.h REQUIRED)
find_library(RULE_VERIFIER_Z3_LIBRARY NAMES z3 REQUIRED)

add_executable(gemm-rule-verifier
  gemm-rule-verifier.cpp
  GatherRule.cpp
  TailSplitRule.cpp
  ReassocRule.cpp)
target_include_directories(gemm-rule-verifier SYSTEM PRIVATE "${RULE_VERIFIER_Z3_INCLUDE}")
target_link_libraries(gemm-rule-verifier PRIVATE "${RULE_VERIFIER_Z3_LIBRARY}")
target_compile_options(gemm-rule-verifier PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(gemm-rule-verifier PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# The tests live in test/rule-verifier, inside the lit suite of test/. That suite is
# configured after this directory, so the two hooks below are deferred to the end of the
# top-level directory: check-gemm-opt builds the tool its suite now runs, and
# check-rule-verifier runs this directory of the suite alone.
function(rule_verifier_hook_tests)
  if(NOT TARGET check-gemm-opt)
    return()
  endif()
  add_dependencies(check-gemm-opt gemm-rule-verifier)
  add_custom_target(check-rule-verifier
    COMMAND "${GEMM_OPT_LIT}" -sv "${PROJECT_BINARY_DIR}/test/rule-verifier"
    DEPENDS gemm-rule-verifier
    USES_TERMINAL
    COMMENT "Running the gemm-rule-verifier lit tests")
endfunction()
cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL rule_verifier_hook_tests)
