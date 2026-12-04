# -*- Python -*-
# The lit suite of the gemm-opt tool. The research suites have their own configurations
# (research/*/lit*); check-gemm-opt runs them all.
import os
import lit.formats

config.name = "gemm-opt"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir", ".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = config.gemm_opt_obj_root + "/test"
# Sources and inputs of the research builds, not lit tests of this suite.
config.excludes = ["Inputs", "CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py.in",
                   "polynomial-summation", "polynomial-summation-mlir",
                   "polynomial-summation-p2a", "polynomial-termination"]

config.substitutions.append(("%gemm-opt", os.path.join(config.gemm_opt_tools_dir, "gemm-opt")))
config.substitutions.append(("%backend-test", os.path.join(config.gemm_opt_tools_dir, "gemm-opt-backend-test")))
config.substitutions.append(("%triton-host-test", os.path.join(config.gemm_opt_tools_dir, "gemm-opt-triton-host-test")))
# The triton target's host shim is built, and its device test may run.
if config.gemm_opt_cuda:
    config.available_features.add("cuda-host")
# The second layer of the hand-off, systolic-mlir's systolic-opt: a tool of another project,
# run only when the build names it (GEMM_OPT_SYSTOLIC_OPT). Nothing here builds or links it.
if getattr(config, "systolic_opt", "") and os.path.exists(config.systolic_opt):
    config.available_features.add("systolic-opt")
    config.substitutions.append(("%systolic-opt", config.systolic_opt))
config.substitutions.append(("%nestreport", os.path.join(config.research_dir, "generalized-gemm-nest-report")))
config.substitutions.append(("%obj_root", config.gemm_opt_obj_root))
config.substitutions.append(("%python", '"%s"' % config.python))
config.substitutions.append(("%src_root", config.gemm_opt_src_root))
config.substitutions.append(("FileCheck", config.filecheck))
config.substitutions.append((" not ", " %s " % config.not_tool))
