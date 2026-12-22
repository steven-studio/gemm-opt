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

