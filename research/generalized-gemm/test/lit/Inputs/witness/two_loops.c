/* Written by hand for term_witness.mlir: the second loop does not terminate. With two
   loops no cycle waypoint is written. */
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
