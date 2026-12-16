func.func @k2_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %mask = arith.constant 1 : i32
  %r0 = arith.constant 0 : i32
  %s0 = arith.constant 3 : i32
  %r1 = arith.constant 1 : i32
  %s1 = arith.constant 7 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i32
  %e0 = arith.cmpi eq, %low, %r0 : i32
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i32
  cf.br ^h(%u0 : i32)
^b1:
  %u1 = arith.addi %i, %s1 : i32
  cf.br ^h(%u1 : i32)
^x:
  return
}
func.func @k4_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %mask = arith.constant 3 : i32
  %r0 = arith.constant 0 : i32
  %s0 = arith.constant 3 : i32
  %r1 = arith.constant 1 : i32
  %s1 = arith.constant 3 : i32
  %r2 = arith.constant 2 : i32
  %s2 = arith.constant 7 : i32
  %r3 = arith.constant 3 : i32
  %s3 = arith.constant 7 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i32
  %e0 = arith.cmpi eq, %low, %r0 : i32
  cf.cond_br %e0, ^b0, ^t1
^t1:
  %e1 = arith.cmpi eq, %low, %r1 : i32
  cf.cond_br %e1, ^b1, ^t2
^t2:
  %e2 = arith.cmpi eq, %low, %r2 : i32
  cf.cond_br %e2, ^b2, ^t3
^t3:
  cf.br ^b3
^b0:
  %u0 = arith.addi %i, %s0 : i32
  cf.br ^h(%u0 : i32)
^b1:
  %u1 = arith.addi %i, %s1 : i32
  cf.br ^h(%u1 : i32)
^b2:
  %u2 = arith.addi %i, %s2 : i32
  cf.br ^h(%u2 : i32)
^b3:
  %u3 = arith.addi %i, %s3 : i32
  cf.br ^h(%u3 : i32)
^x:
  return
}
func.func @k8_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %mask = arith.constant 7 : i32
  %r0 = arith.constant 0 : i32
  %s0 = arith.constant 1 : i32
  %r1 = arith.constant 1 : i32
  %s1 = arith.constant 5 : i32
  %r2 = arith.constant 2 : i32
  %s2 = arith.constant 3 : i32
  %r3 = arith.constant 3 : i32
  %s3 = arith.constant 1 : i32
  %r4 = arith.constant 4 : i32
  %s4 = arith.constant 3 : i32
  %r5 = arith.constant 5 : i32
  %s5 = arith.constant 3 : i32
  %r6 = arith.constant 6 : i32
  %s6 = arith.constant 5 : i32
  %r7 = arith.constant 7 : i32
  %s7 = arith.constant 3 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i32
  %e0 = arith.cmpi eq, %low, %r0 : i32
  cf.cond_br %e0, ^b0, ^t1
^t1:
  %e1 = arith.cmpi eq, %low, %r1 : i32
  cf.cond_br %e1, ^b1, ^t2
^t2:
  %e2 = arith.cmpi eq, %low, %r2 : i32
  cf.cond_br %e2, ^b2, ^t3
^t3:
  %e3 = arith.cmpi eq, %low, %r3 : i32
  cf.cond_br %e3, ^b3, ^t4
^t4:
  %e4 = arith.cmpi eq, %low, %r4 : i32
  cf.cond_br %e4, ^b4, ^t5
^t5:
  %e5 = arith.cmpi eq, %low, %r5 : i32
  cf.cond_br %e5, ^b5, ^t6
^t6:
  %e6 = arith.cmpi eq, %low, %r6 : i32
  cf.cond_br %e6, ^b6, ^t7
^t7:
  cf.br ^b7
^b0:
  %u0 = arith.addi %i, %s0 : i32
  cf.br ^h(%u0 : i32)
^b1:
  %u1 = arith.addi %i, %s1 : i32
  cf.br ^h(%u1 : i32)
^b2:
  %u2 = arith.addi %i, %s2 : i32
  cf.br ^h(%u2 : i32)
^b3:
  %u3 = arith.addi %i, %s3 : i32
  cf.br ^h(%u3 : i32)
^b4:
  %u4 = arith.addi %i, %s4 : i32
  cf.br ^h(%u4 : i32)
^b5:
  %u5 = arith.addi %i, %s5 : i32
  cf.br ^h(%u5 : i32)
^b6:
  %u6 = arith.addi %i, %s6 : i32
  cf.br ^h(%u6 : i32)
^b7:
  %u7 = arith.addi %i, %s7 : i32
  cf.br ^h(%u7 : i32)
^x:
  return
}
