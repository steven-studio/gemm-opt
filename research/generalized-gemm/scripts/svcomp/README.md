# SV-COMP witnesses from a termination report

`witness.py` reads the JSON of `generalized-gemm-termination-report` and writes a witness
in the YAML format, version 2, of https://gitlab.com/sosy-lab/benchmarking/sv-witnesses
(read at commit 3863cda7, 2026-12-15: `format/schemas/`, `user-guide/Witness-Format.md`).
It is outside the analysis and outside everything trusted: it runs after the driver, on
its output, and changes no verdict. Nothing calls it unless asked.

    generalized-gemm-termination-report program.mlir --function=f > report.json
    witness.py export --report report.json --program program.c --data-model LP64 \
        --property termination.prp --witness-out witness.yml --evidence-out evidence.json
    witness.py check witness.yml --program program.c

## What is written

| verdict | witness | content |
|---|---|---|
| PROVEN_TERMINATING | correctness (`invariant_set`) | empty |
| REFUTED_NONTERMINATING, the C program has exactly one `while` and no `for`, `do`, `goto` | violation (`violation_sequence`) | one cycle segment: a `branching` waypoint, constraint `true`, at the `while` |
| REFUTED_NONTERMINATING, any other program | none | |
| anything else (UNKNOWN, PROVEN_TERMINATING_IF_DEFINED) | none | |

The schemas reject unknown keys, and an invariant or a waypoint needs a line and column of
the C program. The analysis has MLIR values and blocks, not C names and positions, so the
proof (cuts, ranks, invariants, obligations) and the refutation (the replayed entry, its
prefix and period, or the recurrent set) are written beside the witness, as JSON
(`--evidence-out`), and not in it.

- The empty correctness witness is valid by the format, which does not ask a witness to
  help ("Witness Validity" in the guide). A validator gets nothing from it and has to
  prove termination itself.
- The cycle waypoint says: the condition of that `while` is true infinitely often. With
  one `while` and no other way to repeat (the importer refuses recursion) every infinite
  run does that, so the witness holds whenever the verdict does. It names no entry
  values: there is no stem.

## Answers false of programs with several loops or `goto` (2026-12-29)

Before, a violation witness was written only for a program of exactly one `while`: the analysis has no C
locations, and that was the one case where a location follows from the text alone. `witness.py export
--clang-dir DIR --work DIR` now does the run the analysis replayed again on the C program (`cycle.py`, its head
says how and what it cannot do) and writes the values of one condition of that run's period. For that the
driver's report has, since the same day, `witness.inputs` (the values the input calls return, in the order of
the run, prefix and period), `witness.parameter_kinds` and `recurrent_set.parameter_kinds`
(`TerminationAnalysis.cpp`; printed after the verdict, nothing of the analysis or of the checker is changed).
Items 4 and 5 of the list below are still open as they are written there: no stem of assumptions, no full
cycle, no location from the analysis itself.

What a witness made so is: a claim that the C program has an infinite run on which that condition takes those
values. What stands behind it is (a) the verdict of the analysis, on the MLIR, and (b) that the C program,
compiled by clang at -O0 and run with the inputs of the replay, repeated the same conditions until it was
stopped (2^20 recorded conditions by default). (b) is not a proof and is not checked by the checker. Where the
C run ends or does not repeat, no witness is written and the reason says so: that is a disagreement between
the replay on the MLIR and the C program run this way, and worth looking at.

The C program is compiled and run on this machine, as the user. `cycle.py` does not look at what the program does,
and nothing keeps it from files or from the network; `--task-budget` limits its CPU time, wall time and memory.
Give it only programs you trust, or leave the run out: `run_termination.py --witness --witness-no-run` (or
`--witness-no-run` after the `OUT_DIR` of `formal_run.sh`) compiles and runs no C program. An answer false whose
witness needs the run then has none (a program with one `while (1)` gets a witness at that `while`). No answer is
lost by that.

Measured 2026-12-29, on the 456 answers false of the two runs `rc2-formal-2026-12-24` and
`rc2-other-1104-budget-formal-2026-12-28` (their MLIR given to the new driver again; outside this repository;
the exporter alone, no limits): the verdict is the same on all 456; 442 witnesses (376 by the C run, 66 by the
one `while`); before: 80. No witness, 14: 8 where the C program asks for more input values than the replay has
(scalars of the entry that are locals read before they are written, not input calls); 3 entries with memory;
2 where the C run ends; 1 recurrent set with different input values. UAutomizer 0.3.2 on 10 of the 336 of the
second run (2 psyco, 3 systemc, 5 minepump; seed 20261229): `FALSE(TERM)` on 9, the validator's own memory
limit (7 GB) on 1 (`transmitter.02.cil.c`).

## What was checked (2026-12-19)

- `witness_test.py` (ctest `generalized-gemm-svcomp-witness`) and
  `test/lit/term_witness.mlir`: both directions, the cases with no witness, and that the
  report is not changed.
- `check` is this script's own reading of the schemas and of the rules on segments. It is
  not WitnessLint.
- WitnessLint 2.4.1-dev (sv-witnesses 3863cda7, `--strictChecking`, with libclang so that
  its AST checks run) on the two witnesses of the lit test: exit code 0 on both; a
  waypoint moved by one column is refused.
- 137 SV-COMP termination tasks (sv-benchmarks 7512b3bc, `BitVectors-Termination.set` and
  `termination-restricted-15`; outside this repository): 78 answers true, 78 witnesses;
  43 answers false, 36 witnesses (7 programs have more than one `while`); WitnessLint
  exit code 0 on all 114; PyYAML reads all 114.

WitnessLint checks the syntax of a witness and where its locations point. No witness
validator was run: nothing here shows that a validator confirms any of these witnesses.

## What is missing for a witness a validator can use

1. **C positions through the conversion.** `benchmarks/cook_wdk/convert.py` compiles
   without debug information, and the MLIR it writes has no source locations. Needed:
   clang `-g`, the `!DILocation` of each branch kept through `convert.py` and
   `mlir-opt --mem2reg` (as `loc(...)` on the operations, or a table beside the file), and
   the driver's cuts and transitions named by those positions in the report.
2. **C names for the state.** A rank or invariant is over block arguments. A
   `loop_transition_invariant` such as `\at(i, AnyPrev) > i` needs each state variable as
   a C variable in scope at the loop (from `llvm.dbg.declare` / `dbg.value`), and the
   term printed as a C expression of the right types and signedness; a term with no C
   counterpart (a poison flag, a pending input) has to be left out or the invariant
   dropped.
3. **The rank as transition invariants.** A lexicographic or per-cut rank is not one
   expression: it has to be written as a disjunction of `\at(..., AnyPrev)` comparisons
   at each loop head, with the invariants as `loop_invariant` entries.
4. **A stem and a full cycle for non-termination.** From the replay: an `assumption`
   waypoint for each nondeterministic value of the entry (the position of each
   `__VERIFIER_nondet_*` call or uninitialised local), then one `branching` waypoint per
   branch of the cycle in order, as in `examples/nonterminating-program-example`. For a
   recurrent set there is no single run to write down; a run of it has to be chosen.
5. **Programs with several loops, `for`, `do`, `goto`.** Follows from 1 and 4: with the
   positions of the branches on the cycle, no restriction to one `while` is needed.
6. **Preprocessed files and several files.** A location is in the original input file,
   whatever `#line` says; the linter finds the file by its hash.
7. **A validator.** Running one (the validators of SV-COMP's termination category) on
   these witnesses, and BenchExec's witness options in the tool-info module.

## Format version 2.1, and what SV-COMP 2026 asks (2026-12-22)

The witnesses are written as `format_version` 2.1 (2.4 before; `--format-version` for
another). SV-COMP 2026's rules (https://sv-comp.sosy-lab.org/2026/rules.php, read
2026-12-22 through a page fetch, the table flattened) name "version 1.0 based on GraphML
and versions 2.0 and 2.1 based on YAML", and for `C.termination` give correctness
witnesses as "2.1* (demo mode)" and violation witnesses as "1.0, 2.1", with "No witnesses
for the TRUE results are required in the base categories where the table says that the
correctness witnesses are not supported or supported only in a demo mode". So an answer
false counts only with a confirmed violation witness, and an answer true needs none. The
cycle segments written here are in the format since 2.1 (sv-witnesses `changelog.md`).

Measured, outside this repository (sv-benchmarks 7512b3bc):

- Two tasks at 2.1 (`cstrncpy-alloca-1`, true; `Velroyen-alloca`, false): WitnessLint
  reports "Witness Version: 2.1" and exit code 0 on both. UAutomizer 0.3.2 (script
  version c425bfe6, Java 21) as validator of the violation witness, 90 s limit, not under
  BenchExec: `FALSE(TERM)`, its log saying it only considers the traces the witness
  accepts. At 2.4 it gave the same, and `TRUE` for the empty correctness witness, of
  which its log says "Witness did not contain any usable entries".
- The 150 answers false of 1105 tasks (the exporter alone, on the reports of a 60 s run):
  102 violation witnesses, each passing `check` and WitnessLint; 46 programs that are not
  of exactly one `while` and nothing else get none, and 2 answers had no report kept. No
  validator was run on the 102.


## Three checks of a violation witness (2027-01-01)

Each answers a question of its own, and none stands for another.

| | question | with | what the answer is worth |
|---|---|---|---|
| 1 | does a validator of the competition confirm the witness? | `revalidate.py --validator CMD --second-validator CMD`: UAutomizer (`validate_uautomizer.py`), and where it does not confirm, CPAchecker (`validate_cpachecker.py`) | the point of an answer false (`official-rule`; the rules ask for one validator). Not that the witness is right: CPAchecker confirms wrong ones, too |
| 2 | does the run go on for ever that the witness is about? | `replay_witness.py` | ACCEPTED: with these input values the program was seen to come back to a complete state, with nothing undefined on the way. Of a small part of C only, and no point of the competition |
| 3 | why does UAutomizer not confirm it? | its log and its source, read by hand; the cause found is below | no more than the reason |

**1, the second validator.** CPAchecker is not in this repository. What `validate_cpachecker.py` runs is the
release file `CPAchecker-4.2.2-unix.zip` (doi 10.5281/zenodo.17777566, SHA-256 `183adce1…656525f`), unpacked
anywhere outside; before each validation it hashes every file of it, and where one differs it does not start it
(`NOT_RUN`). The command line is that of the official logs of SV-COMP 2026, and the limits are those of a
violation witness there (2 CPUs, 7 GB, 90 s of CPU time), on the whole process tree.

    revalidate.py RUN NEW --property termination.prp --task termination-bwb/or-04.c \
        --validator "validate_uautomizer.py --ultimate DIR --java-bin DIR" \
        --second-validator "validate_cpachecker.py --cpachecker DIR --java-bin DIR" \
        --score-cmd "python3 score.py all OFFICIAL_DIR {scored} {out}"

Measured 2027-01-01 on the five witnesses named below, as the run of 2026-12-29 wrote them (outside this repository;
not a formal run): UAutomizer `UNKNOWN` on all five, CPAchecker `FALSE(TERM)` on all five, with 3.0 to 34.4 s of CPU
time. `official-rule` then counts 429 answers false, 424 before. CPAchecker also says `FALSE(TERM)` of the two
witnesses written wrong.

**2, the replay.** `replay_witness.py WITNESS.yml PROGRAM.c --evidence EVIDENCE.json` (the input values of our
evidence file; or `--inputs 0,1`; or those the witness names itself) runs the C program statement by statement
on 32-bit ints, along the waypoints of the witness, until a state comes back. It uses no prover, no solver and no
validator, and no code of this repository. `ACCEPTED`, `REJECTED` and `NOT_CHECKED` have the exit codes 0, 3 and
4. Signed overflow, which C leaves undefined, is a reason to reject: a run that only repeats because the
numbers wrap around is no run of the program. The C it knows is one function, `main`, with variables of type
int; the rest is `NOT_CHECKED`, as is a witness without input values. Its result is not written into a score table.

Measured the same day: `ACCEPTED` on the five; on the two written wrong, for two programs that end on every input,
`REJECTED` with 93 of 94 choices of input values and never `ACCEPTED` (with 2147483647 for both inputs of
`not-03.c` the program runs 2^31 - 1 rounds, and the script stops at 1,000,000: `NOT_CHECKED`). Of all 452
violation witnesses of that run it accepts 13 and rejects none; 438 programs use C it does not know, and for one
it has too few input values.

**3, why UAutomizer 0.3.2 leaves five right witnesses undecided** (`and-05-false`, `not-02`, `or-04`, `or-05`,
`or-05-false` of `termination-bwb`; the files named are of `ultimate-pa/ultimate` at c425bfe6, which that release
names as its version). Not the format: its log says that it reads each of them as a violation witness and looks
only at the traces the witness accepts, and it confirms other witnesses of the same form. It does not say that one
of them is wrong either: the result is `UNKNOWN`. There are two causes.

- `and-05-false`, `or-04`, `or-05`, `or-05-false`: the validator. For termination it computes on unbounded
  integers. There `a & b` and `a | b` are exact where one side is 0, where both are equal and for some literals, and
  otherwise bounds on the result (`BitabsTranslation.java:76` and `:208`), and a run with such bounds in it is
  never reported as infinite (`AbstractBuchiCegarLoop.java:419`, `:786`). Every infinite run of these four programs comes back to such
  an operation, so no other form of the witness helps. Its wrapper then looks for settings with bit vectors, and
  the release has none for termination.
- `not-02`: our witness. One round of the loop is (x, y) -> (y, -1-x), and the state is back after four rounds. The
  cycle we write is one round, and one round has neither of the two arguments UAutomizer looks for, a fixed point
  and a sum of geometric series with factors that are not negative (`NonTerminationArgumentSynthesizer.java:421`).
  With the same cycle segment written four times it confirms the witness (measured 2027-01-01; written twice, it
  does not). `witness.py` writes one segment for a program of one `while`, and that is not changed here.

## The benchmark runner and the provenance of a run

`run_termination.py` is the runner of the SV-COMP termination tasks: C to MLIR by
`benchmarks/cook_wdk/convert.py`, the driver on each program by `benchmarks/cook_wdk/run.py`,
the witnesses by `witness.py`, the table `scored.tsv`. Until 2026-12-23 it was kept outside
this repository (`run_gemm_termination.py`, SHA-256 `4655cdac…7bc4d` of the copy it was taken
from); the answers and the score are computed as there.

`provenance.py` writes, for every run and by the run itself, what the Mandatory Experiment
Provenance Protocol of `CLAUDE.md` asks for, into `OUT/provenance/`:

| item | where |
|---|---|
| 1 commit, branch, status, patch | `manifest.json` (`git`), `repository.working-tree.patch`, `repository.status.txt`, `repository.untracked.sha256` |
| 2 executables | `manifest.json` (`executables`): converter, driver, `mlir-opt`, `clang`, the checker library. The checker is linked into the driver: the driver's hash is the checker's |
| 3 build | `build/build.log` (`ninja -v`), `build/build-commands.txt`, `build/CMakeCache.txt`, `build/build.json` |
| 4 versions | `manifest.json` (`versions`): what each tool prints, the commit of the LLVM checkout, the Z3 library and the solver each report names |
| 5 machine | `manifest.json` (`machine`): `lscpu`, `/proc/meminfo`, `/etc/os-release`, `uname`, jobs, load |
| 6 configuration | `manifest.json` (`configuration`): every option of the driver with its default and the value given; what `convert.py` parsed, defaults included; the `GG_*` variables; the command of each task in `NAME/results.tsv` |
| 7 benchmark | `manifest.json` (`benchmark`): commit and status of the benchmark checkout; `tasks.tsv`: every task with the SHA-256 of its definition and its source |
| 8 per task | `tasks.tsv`: outcome, CPU seconds, wall seconds, both limits, which limit ended it, the peak resident memory of the driver process (`peak_rss_kb`, from `os.wait4`), report, witness |
| 9 checks | `tasks.tsv`: obligations discharged and the checker's status from the report; the validator's result for each witness (`NAME/witnesses/*.validation.txt`) and, where the validator writes a `limits.json`, what ended it and the CPU seconds, wall seconds and peak memory of its whole process tree; `described-N.txt`: what `--describe-cmd` printed (versions and hashes of the validator and its Java) |
| 10 results and scoring | `NAME/raw/`, `scored.tsv`, `score/`, `scripts/` (copies of the scripts run), `OUT/SHA256SUMS` |
| 11 time | `manifest.json` (`started`, `finished`); `started` of each task in `NAME/results.tsv` |
| 12 no overwrite | `OUT` must not exist, and that is what keeps an earlier run: a run only writes into the directory it made. The records of `provenance.py` and the files `run_termination.py` writes are opened for exclusive creation; `benchmarks/cook_wdk/run.py` writes `raw/`, `results.partial.tsv` and `results.tsv` of each subset without that check, inside the new directory |

`OUT/provenance/CHECK.txt` lists the twelve items as PRESENT, INCOMPLETE (with what is
missing) or UNKNOWN, and `provenance.py verify OUT` computes it again: it reads every file
`OUT/SHA256SUMS` lists, hashes it and compares, and names each file that differs, is gone, or is
in `OUT` without being listed (item 10 is INCOMPLETE then). `verify OUT --read-only` writes
nothing, for a run that is kept as it is; without `--read-only` it writes `CHECK.json`,
`CHECK.txt` and `CHECK.sha256` of `OUT` again. Symbolic links are neither listed nor looked for:
a run makes none. Item 9 is INCOMPLETE when a validation did not run (`NOT_RUN`, `NOT_LIMITED`,
no output) or the validator's description of itself failed. Until 2026-12-23 `verify` only looked whether the
files were there. `CHECK.txt` and `CHECK.json` cannot be in a list they are written after; their
hashes are in `provenance/CHECK.sha256`. A run is FORMAL only
when all twelve are PRESENT. That needs `--build-dir DIR --clean-build` (the run builds the
driver, at most 4 jobs, and keeps the whole log), `--witness --validator CMD` and
`--score-cmd CMD`. Without one of them the run still ends, and says which item is incomplete.

Scores. `score.py` and `rank_meta.py` are the scoring scripts (`rank_meta.py`: the copy used
for every table so far, SHA-256 `83009f8a…b750b`, unchanged). `--score-cmd "python3 score.py all
OFFICIAL_DIR {scored} {out}"` writes three tables and the ranking over each:

| table | an answer counts when |
|---|---|
| `by-verdict` | it is given |
| `official-rule` | false: its violation witness is confirmed by the validator, or by the second one where `revalidate.py` asked one; true: it is given |
| `all-validated` | false and true: its witness is confirmed |

`official-rule` is the rule of SV-COMP 2026 for termination: its rules (rules.php, "Witnesses")
have correctness witnesses of `C.termination` in demo mode and ask for no witness of a TRUE
result there. `all-validated` asks for more than the competition did and is not its score. A
wrong answer keeps its penalty in all three. A task that every tool has as `invalid task` in the
official result files is in none of them, whatever our answer (`tables/invalid-in-official.tsv`).

A run that is interrupted keeps its records: `scored.tsv` gets a line as each task is done,
`NAME/results.partial.tsv` a line as each program is analysed, `NAME/done/` what was recorded
of each task. `score.py rebuild OUT NEW.tsv` writes the table again from them; for a run that
ended it is `scored.tsv` byte for byte, and the run checks that itself (item 10). An
interrupted run has no manifest and is not FORMAL. It is not continued.

`--hash-file PATH` records the SHA-256 of a file the run depends on and does not copy, such as
the validator's program. With `--clean-build` the build directory is configured again first
(`cmake DIR`), so that what the configuration prints is in `build/build.log`.

The validator and its limits. `limited.py` runs a command in a control group of its own
(cgroup v2, a scope of the user's systemd): a limit of CPU seconds, of memory (no swap) and of
CPUs (`cpu.max` and the affinity) on the command and everything it starts, and a record of what
the group used (`cpu.stat`, `memory.peak`, `pids.peak`). Where the limits cannot be applied the
command is not run, no record is written, and the exit code is 125 or the one of `systemd-run`.
A process that asks systemd for a scope of its own leaves the group and its limits; UAutomizer
was not seen to do that, and nothing checks for it (see the head of `limited.py` for this and
for what happens when the limiter itself is killed). `validate_uautomizer.py` is the validator command of the
runner over it: UAutomizer with, by default, the limits of SV-COMP 2026 for validators (2 CPUs,
7 GB, 90 s of CPU time for a violation witness, 300 s for a correctness witness). Its last line
is the validator's result, or `TIMEOUT (CPU limit)`, `TIMEOUT (wall limit)`, `OUT_OF_MEMORY`,
`NOT_LIMITED`, `NO_RESULT`, `NOT_RUN (...)` (the validator is not installed there, or the
directory of the validation already holds one); none of these confirms a witness. `validate_uautomizer.py ...
describe` prints the versions and hashes that `--describe-cmd` records. The validations of the
run of the release candidate (2026-12-23) were made by a shell script outside this repository
with `ulimit -t`, which limits each process and not the tree: there one validation that
confirmed a witness had used 482 CPU seconds against a limit of 300.

`revalidate.py RUN NEW --property PRP --validator CMD` gives the witnesses of a finished run to
a validator again and scores the run with the new results, in a new directory outside `RUN`;
`RUN` is only read, and `scored.tsv`, `provenance/tasks.tsv`, each witness and each program are
first compared with the hashes the run recorded. The property file is the one given on the
command line; where the run recorded the hash of its own (`hashed_files` of its manifest, as
`formal_run.sh` does since 2026-12-24) the two are compared and another file is refused, and
where it did not, `revalidation.json` says UNKNOWN for that. `--second-validator CMD` gives each witness that the
first validator does not confirm to another one: `validations.tsv` then has the result of both and which of
them confirmed, and `scored.tsv` the column `second_validation`, which `score.py` counts like `validation`.
`--task TASK` (may be repeated) validates the witnesses of these tasks only; the rows of the others stay as the
run has them.

`formal_run.sh CHECKOUT OUT` is the whole run with the options of the release candidate and, since
2026-12-31, `--mutual-recursion=inline --recursion-returns=slice --recursion-stack=tabled` (the
defaults of `convert.py`, given all the same); see section 9 of `REPRODUCE.md`. The first line of a converted file names the options `convert.py`
worked with. Before it builds anything or makes `OUT`, `formal_run.sh` converts one small program with
the options of the run and looks at that line: where one of them is missing (a checkout whose
`convert.py` does not know it, an argument that takes it back) it starts nothing and says which. The
program has three functions that are refused where one of those three options is off, one each. The
line is printed and kept in `OUT.launch/command.txt`.

`score.py` names a timeout after the limit that ended the task (`Timeout (CPU limit)`,
`Timeout (wall limit)`; until 2026-12-23 every one was written "wall limit"), and
`tables/official-results.sha256` lists the official result files the tables were made from.
`rank_meta.py` prints the rule of the table it was given instead of one fixed sentence.

Tests: `provenance_test.py`, `witness_test.py`, `limited_test.py`, `replay_witness_test.py` (`ctest -R svcomp`).
`replay_witness_test.py` has the five witnesses above and two written wrong on purpose (`testdata/replay/`), and
compares the C of the replay with clang on 400 programs made at random (values, order and what is undefined).
`limited_test.py` (class `Budget`) holds the tests of `--task-budget`: a conversion ended at the CPU, wall and
memory limit with its whole process tree, the analysis ended at what was left, and no analysis where nothing was.
`limited_test.py` needs cgroup v2 with the cpu, memory and pids controllers delegated to the
user; where that is missing its tests are skipped, and fail instead with `GG_REQUIRE_LIMITS=1`.

Limits of what is recorded:

- The driver prints no table of its options. Their defaults are read from
  `TerminationReport.cpp` of the recorded tree; this is the source of the driver only when the
  run built it (`built_here` in the manifest), and item 6 is INCOMPLETE otherwise.
- The build directory is first configured before the run; of that configuration the run has
  `CMakeCache.txt`, and the log of configuring it again.
- A validator is a command of the machine the run is on; its script is copied and hashed,
  the validator itself only where `--hash-file` names its files.
- CPU time and peak memory of a task are those of the driver process (`os.wait4`), not of the
  conversion; the limit of CPU time is `RLIMIT_CPU` of that process, and there is no limit of
  memory and no CPU of its own. With `--task-memory 15GB [--task-cores 2]` each analysis is run
  under `limited.py` instead: the limits of CPU time, memory and CPUs are those of a control
  group, `cpu_seconds` and `peak_rss_kb` are the group's (the record is
  `NAME/raw/TASK.json.limits.json`), an analysis the kernel ended for its memory has the outcome
  `OUT_OF_MEMORY`, and one whose limits could not be put in place `NOT_LIMITED`; both are
  answers "unknown". The conversion (clang, `mlir-opt`, `convert.py`) is limited in neither case.
- With `--task-budget` (and `--cpu`, `--task-memory`) the limits are those of a task's conversion and analysis
  together: each program is converted in a process of its own (`conversion.py`, which loads `convert.py` unchanged)
  in a control group with the limits of the task, and its analysis gets what the conversion left of the CPU time
  and of the wall time (`run.py --used`). A conversion a limit ends is an answer "unknown" (outcome `TIMEOUT`,
  bucket "Timeout in the conversion (CPU limit)"; `OUT_OF_MEMORY`; `NOT_LIMITED`); an error of the converter is
  "Conversion failed" and no longer ends the run. `provenance/tasks.tsv` then has `conversion_cpu_seconds`,
  `conversion_wall_seconds`, `conversion_ended_by`, `conversion_peak_memory_bytes`, `task_cpu_seconds` (both
  steps) and `task_cpu_limit`; `cpu_seconds`, `cpu_limit` and `wall_limit` stay those of the analysis (0 where a
  limit ended the conversion and no analysis was started). `manifest.json` says which of the two a run was
  (`task_limits`). Every run before 2026-12-28, the runs of the release candidates among them, was made without:
  their conversions were not limited and not timed, so a table of such a run and one of a run with
  `--task-budget` are under two different limits. The validator has its own limits, which are not part of the
  task's.
- Since 2026-12-29, with `--task-budget` and `--witness`, the witness of an answer is written within the limits
  of the task as well: `witness.py export` runs under `limited.py` with what the conversion and the analysis left
  of the CPU time and of the wall time (`NAME/witnesses/TASK.export.limits.json`). Where a limit ends it, or less
  than a second is left for it, the task has no answer (outcome `TIMEOUT`, bucket "Timeout in the witness export
  (CPU limit)"; `OUT_OF_MEMORY`; `NOT_LIMITED`), with what the analysis had said kept in the reason.
  `provenance/tasks.tsv`: `witness_cpu_seconds`, `witness_wall_seconds`, `witness_ended_by`; `task_cpu_seconds` is
  the sum of the three steps; `manifest.json`: `task_limits.witness_in_the_budget`. The run of 2026-12-28 with
  `--task-budget` (commit 4c7c2ef) did not limit the witness export. Without `--task-budget` it is not limited.
- `limited.py` reads the group's CPU time every 0.05 s: a tree may be over its limit by what it
  uses in one such interval before it is killed.
