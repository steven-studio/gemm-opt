// Input of records_gate_mutants.test and contract_mutants.test: a loop with no binding
// (GemmOpt/NestBinding.h). It reads %w, a memref that is no root of the function: neither
// an argument nor an allocation.
func.func @viewed(%a: memref<4xf32>, %b: memref<4xf32>) {
  %w = memref.cast %a : memref<4xf32> to memref<?xf32>
  affine.for %i = 0 to 4 {
    %x = affine.load %w[%i] : memref<?xf32>
    affine.store %x, %b[%i] : memref<4xf32>
  }
  return
}
