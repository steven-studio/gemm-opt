/* Written by hand for term_witness.mlir: two loops, and the text does not say of either that it
   ends (the first counts down). No cycle waypoint is written. */
int main(void) {
  int i = 3;
  while (i > 0) {
    i = i - 1;
  }
  for (;;) {
    i = 1 - i;
  }
  return 0;
}
