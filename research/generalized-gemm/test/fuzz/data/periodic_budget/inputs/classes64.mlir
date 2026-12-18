func.func @k2_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %mask = arith.constant 1 : i64
  %r0 = arith.constant 0 : i64
  %s0 = arith.constant 3 : i64
  %r1 = arith.constant 1 : i64
  %s1 = arith.constant 7 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i64
  %e0 = arith.cmpi eq, %low, %r0 : i64
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i64
  cf.br ^h(%u0 : i64)
^b1:
  %u1 = arith.addi %i, %s1 : i64
  cf.br ^h(%u1 : i64)
^x:
  return
}
func.func @k4_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %mask = arith.constant 3 : i64
  %r0 = arith.constant 0 : i64
  %s0 = arith.constant 3 : i64
  %r1 = arith.constant 1 : i64
  %s1 = arith.constant 3 : i64
  %r2 = arith.constant 2 : i64
  %s2 = arith.constant 7 : i64
  %r3 = arith.constant 3 : i64
  %s3 = arith.constant 7 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i64
  %e0 = arith.cmpi eq, %low, %r0 : i64
  cf.cond_br %e0, ^b0, ^t1
^t1:
  %e1 = arith.cmpi eq, %low, %r1 : i64
  cf.cond_br %e1, ^b1, ^t2
^t2:
  %e2 = arith.cmpi eq, %low, %r2 : i64
  cf.cond_br %e2, ^b2, ^t3
^t3:
  cf.br ^b3
^b0:
  %u0 = arith.addi %i, %s0 : i64
  cf.br ^h(%u0 : i64)
^b1:
  %u1 = arith.addi %i, %s1 : i64
  cf.br ^h(%u1 : i64)
^b2:
  %u2 = arith.addi %i, %s2 : i64
  cf.br ^h(%u2 : i64)
^b3:
  %u3 = arith.addi %i, %s3 : i64
  cf.br ^h(%u3 : i64)
^x:
  return
}
func.func @k8_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %mask = arith.constant 7 : i64
  %r0 = arith.constant 0 : i64
  %s0 = arith.constant 1 : i64
  %r1 = arith.constant 1 : i64
  %s1 = arith.constant 5 : i64
  %r2 = arith.constant 2 : i64
  %s2 = arith.constant 3 : i64
  %r3 = arith.constant 3 : i64
  %s3 = arith.constant 1 : i64
  %r4 = arith.constant 4 : i64
  %s4 = arith.constant 3 : i64
  %r5 = arith.constant 5 : i64
  %s5 = arith.constant 3 : i64
  %r6 = arith.constant 6 : i64
  %s6 = arith.constant 5 : i64
  %r7 = arith.constant 7 : i64
  %s7 = arith.constant 3 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i64
  %e0 = arith.cmpi eq, %low, %r0 : i64
  cf.cond_br %e0, ^b0, ^t1
^t1:
  %e1 = arith.cmpi eq, %low, %r1 : i64
  cf.cond_br %e1, ^b1, ^t2
^t2:
  %e2 = arith.cmpi eq, %low, %r2 : i64
  cf.cond_br %e2, ^b2, ^t3
^t3:
  %e3 = arith.cmpi eq, %low, %r3 : i64
  cf.cond_br %e3, ^b3, ^t4
^t4:
  %e4 = arith.cmpi eq, %low, %r4 : i64
  cf.cond_br %e4, ^b4, ^t5
^t5:
  %e5 = arith.cmpi eq, %low, %r5 : i64
  cf.cond_br %e5, ^b5, ^t6
^t6:
  %e6 = arith.cmpi eq, %low, %r6 : i64
  cf.cond_br %e6, ^b6, ^t7
^t7:
  cf.br ^b7
^b0:
  %u0 = arith.addi %i, %s0 : i64
  cf.br ^h(%u0 : i64)
^b1:
  %u1 = arith.addi %i, %s1 : i64
  cf.br ^h(%u1 : i64)
^b2:
  %u2 = arith.addi %i, %s2 : i64
  cf.br ^h(%u2 : i64)
^b3:
  %u3 = arith.addi %i, %s3 : i64
  cf.br ^h(%u3 : i64)
^b4:
  %u4 = arith.addi %i, %s4 : i64
  cf.br ^h(%u4 : i64)
^b5:
  %u5 = arith.addi %i, %s5 : i64
  cf.br ^h(%u5 : i64)
^b6:
  %u6 = arith.addi %i, %s6 : i64
  cf.br ^h(%u6 : i64)
^b7:
  %u7 = arith.addi %i, %s7 : i64
  cf.br ^h(%u7 : i64)
^x:
  return
}
