/* Written by hand for term_witness.mlir: i goes up to 10 and down to 0 for ever, from
   any start in [0, 10]. The word while in this comment is not a loop. */
extern int __VERIFIER_nondet_int(void);

int main(void) {
  int i = __VERIFIER_nondet_int();
  int up = 0;
  while (0 <= i && i <= 10) {
    if (i == 10) {
      up = 0;
    }
    if (i == 0) {
      up = 1;
    }
    if (up == 1) {
      i = i + 1;
    } else {
      i = i - 1;
    }
  }
  return 0;
}
