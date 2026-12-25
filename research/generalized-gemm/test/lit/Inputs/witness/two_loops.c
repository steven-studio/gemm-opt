/* Written by hand for term_witness.mlir: the second loop does not terminate. The first
   counts up to 3 and is left out, and the cycle waypoint is in the second. */
int main(void) {
  int i = 0;
  while (i < 3) {
    i = i + 1;
  }
  for (;;) {
    i = 1 - i;
  }
  return 0;
}
