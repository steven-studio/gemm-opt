/* Included before every benchmark (convert.py): what the programs use and do not declare.
   assume(c): a run on which c is false ends at once.
   Nothing else is defined here on purpose: ecdisp.c calls min(), which has no body in the
   benchmark, and a function with no body returns any value (as nondet() does). */
#define assume(c) do { if (!(c)) return 0; } while (0)
