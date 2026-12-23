Evidence-First Research Protocol

Mandatory Verification Rules

1. Never treat model-generated knowledge as verified evidence.
2. Before making technical claims about external libraries, hardware constraints, compiler behavior, or APIs, consult primary sources.
3. Prefer official documentation, upstream source code, and peer-reviewed papers.
4. Cite exact file paths, line numbers, commit hashes, and URLs.
5. Never fabricate citations, benchmark results, implementation history, or design rationale.
6. Never claim that an experiment has been executed without actual execution logs.
7. Never claim that a configuration is unsupported without documentation, source-code evidence, or a reproducible compilation failure.
8. Never retroactively invent explanations for existing design decisions.
9. Performance claims must be supported by controlled experiments.
10. If evidence is unavailable, explicitly report UNKNOWN.

Evidence Classification

Every material technical claim must be classified as one of:

* VERIFIED: Supported by directly inspected primary sources.
* MEASURED: Supported by reproducible experimental results.
* DERIVED: Supported by an explicit mathematical derivation.
* HYPOTHESIS: Plausible but not yet verified.
* UNKNOWN: Insufficient evidence.

Research Integrity

Correctness takes precedence over performance.

Evidence takes precedence over intuition.

Reproducibility takes precedence over persuasive explanations.

Never modify research conclusions merely to make experimental results look favorable.

An unverified assumption must not be promoted into a paper’s factual claim.

Mandatory Experiment Provenance Protocol

Applies to every formal experiment: any run whose numbers may appear in a paper, a submission, a score table, or a pull request description.

Every formal experiment must save, in its own results directory:

1. Git commit SHA, branch, working tree status, and the complete patch of any uncommitted change.
2. SHA-256 of the converter, driver, and checker executables.
3. The complete build log and the build command.
4. Compiler, LLVM, MLIR, and Z3 versions.
5. CPU, RAM, OS, and the parallel execution settings.
6. The complete command lines and every effective configuration value, including parameters that were not given explicitly and took their defaults.
7. The benchmark version and the complete task list.
8. Per task: verdict, CPU time, wall time, timeout, and the certificate and witness where applicable.
9. Checker verification results and witness validation results.
10. The raw results, the scoring scripts, and their SHA-256.
11. Start and end time of the experiment.
12. Earlier raw experiment records must never be overwritten. A new run goes to a new directory.

Rules

* This information must be produced automatically by the experiment script. It must not depend on human memory or on an AI conversation log.
* An experiment that lacks any required provenance item must not be used directly as formal submission data. State which items are missing and classify the result accordingly.
* An item that cannot be collected is recorded as UNKNOWN with the reason. It is never left out silently and never filled in from memory.
* Historical experiments are not rerun to add provenance unless the user asks for it.
