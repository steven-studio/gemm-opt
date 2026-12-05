# gemm-rule-verifier: an offline checker of loop rewrite rules.
#
# The rules are the table of GemmOpt/RewriteRuleSpec.h (lib/GemmOpt/RewriteRuleTable.cpp),
# which gemm-opt reads too; this tool translates them into Z3 queries. It links Z3 through
# the C++ API, the way generalized-gemm-z3 does (research/generalized-gemm/CMakeLists.txt),
# and besides the table (which includes the standard library only) nothing else of this
# repository.
#
#   ninja -C build gemm-rule-verifier
#   ninja -C build check-rule-verifier        (the lit tests of test/rule-verifier)
find_path(RULE_VERIFIER_Z3_INCLUDE z3++.h REQUIRED)
find_library(RULE_VERIFIER_Z3_LIBRARY NAMES z3 REQUIRED)

add_executable(gemm-rule-verifier
  gemm-rule-verifier.cpp
  SpecTranslator.cpp
  Replay.cpp
  "${PROJECT_SOURCE_DIR}/lib/GemmOpt/RewriteRuleTable.cpp")
target_include_directories(gemm-rule-verifier PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_include_directories(gemm-rule-verifier SYSTEM PRIVATE "${RULE_VERIFIER_Z3_INCLUDE}")
target_link_libraries(gemm-rule-verifier PRIVATE "${RULE_VERIFIER_Z3_LIBRARY}")
target_compile_options(gemm-rule-verifier PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(gemm-rule-verifier PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# The gate of the build. Before any file of gemm-opt is compiled, the verifier checks every
# rule of the table, with all its guards, at each element and index width the table states it
# for (--verify-all-rules). Only when every one is VERIFIED does it write the certificate: the
# list of what was verified and the digest of the table, which gemm-opt is compiled with
# (lib/GemmOpt/RuleFastPathMatcher.cpp includes it). A rule that is REFUTED or INCONCLUSIVE
# leaves no certificate and a nonzero exit status, and the build of gemm-opt stops there.
#
# The verifier is rebuilt when the table changes (it compiles RewriteRuleTable.cpp), and the
# gate runs again whenever the verifier is rebuilt.
set(GEMM_OPT_RULE_GATE_TIMEOUT_MS "60000" CACHE STRING
  "Z3's limit per query, in milliseconds, when the build verifies the rule table")
set(GEMM_OPT_RULE_CERTIFICATE_DIR "${PROJECT_BINARY_DIR}/generated" CACHE INTERNAL "")
set(GEMM_OPT_RULE_CERTIFICATE "${GEMM_OPT_RULE_CERTIFICATE_DIR}/GemmOpt/VerifiedRules.inc" CACHE INTERNAL "")
add_custom_command(
  OUTPUT "${GEMM_OPT_RULE_CERTIFICATE}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${GEMM_OPT_RULE_CERTIFICATE_DIR}/GemmOpt"
  COMMAND gemm-rule-verifier --verify-all-rules --timeout-ms "${GEMM_OPT_RULE_GATE_TIMEOUT_MS}"
          --certificate "${GEMM_OPT_RULE_CERTIFICATE}"
  DEPENDS gemm-rule-verifier
  COMMENT "Rule gate: gemm-rule-verifier --verify-all-rules (every rule of the table must be VERIFIED)"
  VERBATIM)
add_custom_target(gemm-rule-gate DEPENDS "${GEMM_OPT_RULE_CERTIFICATE}")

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
