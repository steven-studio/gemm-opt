func.func @a_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @a_nsw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 overflow<nsw> : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @a_le_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi sle, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @a_le_nsw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi sle, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 overflow<nsw> : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @b3_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @b3_nsw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 overflow<nsw> : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @b2_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @b2_nsw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 overflow<nsw> : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @c_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c2 = arith.constant 2 : i64
  %a = arith.constant 3 : i64
  %b = arith.constant 7 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i64
  %e = arith.cmpi eq, %r, %c0 : i64
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a : i64
  cf.br ^h(%p : i64)
^f:
  %q = arith.addi %i, %b : i64
  cf.br ^h(%q : i64)
^x:
  return
}

func.func @c_nsw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c2 = arith.constant 2 : i64
  %a = arith.constant 3 : i64
  %b = arith.constant 7 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i64
  %e = arith.cmpi eq, %r, %c0 : i64
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a overflow<nsw> : i64
  cf.br ^h(%p : i64)
^f:
  %q = arith.addi %i, %b overflow<nsw> : i64
  cf.br ^h(%q : i64)
^x:
  return
}

func.func @c4_wrap(%n: i64) {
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

func.func @c_le_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %mask = arith.constant 1 : i64
  %r0 = arith.constant 0 : i64
  %s0 = arith.constant 3 : i64
  %r1 = arith.constant 1 : i64
  %s1 = arith.constant 7 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi sle, %i, %n : i64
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

func.func @c13_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %mask = arith.constant 1 : i64
  %r0 = arith.constant 0 : i64
  %s0 = arith.constant 1 : i64
  %r1 = arith.constant 1 : i64
  %s1 = arith.constant 3 : i64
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

func.func @c17_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %mask = arith.constant 1 : i64
  %r0 = arith.constant 0 : i64
  %s0 = arith.constant 1 : i64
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

func.func @c36_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %mask = arith.constant 1 : i64
  %r0 = arith.constant 0 : i64
  %s0 = arith.constant 3 : i64
  %r1 = arith.constant 1 : i64
  %s1 = arith.constant 6 : i64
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

func.func @c5111_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %mask = arith.constant 3 : i64
  %r0 = arith.constant 0 : i64
  %s0 = arith.constant 5 : i64
  %r1 = arith.constant 1 : i64
  %s1 = arith.constant 1 : i64
  %r2 = arith.constant 2 : i64
  %s2 = arith.constant 1 : i64
  %r3 = arith.constant 3 : i64
  %s3 = arith.constant 1 : i64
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

func.func @c_pos_odd(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c2 = arith.constant 2 : i64
  %a = arith.constant 7 : i64
  %b = arith.constant 3 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i64
  %c1 = arith.constant 1 : i64
  %e = arith.cmpi eq, %r, %c1 : i64
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a : i64
  cf.br ^h(%p : i64)
^f:
  %q = arith.addi %i, %b : i64
  cf.br ^h(%q : i64)
^x:
  return
}

func.func @d_dec(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%n : i64)
^h(%i: i64):
  %g = arith.cmpi sgt, %i, %c0 : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @d_dec_ge(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%n : i64)
^h(%i: i64):
  %g = arith.cmpi sge, %i, %c0 : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @d_dec3(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%n : i64)
^h(%i: i64):
  %g = arith.cmpi sgt, %i, %c0 : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @d_dec3_nsw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%n : i64)
^h(%i: i64):
  %g = arith.cmpi sgt, %i, %c0 : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 overflow<nsw> : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @g_u3(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi ult, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @g_u2(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi ult, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @g_ule(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi ule, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @g_uge0(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%n : i64)
^h(%i: i64):
  %g = arith.cmpi uge, %i, %c0 : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @g_dec3(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%n : i64)
^h(%i: i64):
  %g = arith.cmpi ugt, %i, %c0 : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @g_ne2(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%n : i64)
^h(%i: i64):
  %g = arith.cmpi ne, %i, %c0 : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c2 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @g_ne1(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi ne, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @g_nuw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi ult, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 overflow<nuw> : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @h_even(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %max : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @h_true() {
  %t = arith.constant true
  cf.br ^h
^h:
  cf.cond_br %t, ^h, ^x
^x:
  return
}

func.func @h_dbl_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c1 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %c2 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @j_dbl_nsw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c1 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %c2 overflow<nsw> : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @j_sq_nsw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c7 = arith.constant 7 : i64
  %max = arith.constant 9223372036854775807 : i64
  cf.br ^h(%c2 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %i overflow<nsw> : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @j_halve(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^h(%n : i64)
^h(%x: i64):
  %g = arith.cmpi sgt, %x, %c0 : i64
  cf.cond_br %g, ^b, ^e
^b:
  %o = arith.andi %x, %c1 : i64
  %odd = arith.cmpi eq, %o, %c1 : i64
  cf.cond_br %odd, ^t, ^f
^t:
  %d = arith.subi %x, %c1 : i64
  cf.br ^h(%d : i64)
^f:
  %s = arith.shrsi %x, %c1 : i64
  cf.br ^h(%s : i64)
^e:
  return
}

func.func @j_step_wrap(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^h(%c0, %c1 : i64, i64)
^h(%i: i64, %k: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^e
^b:
  %p = arith.addi %i, %k : i64
  %q = arith.addi %k, %c1 : i64
  cf.br ^h(%p, %q : i64, i64)
^e:
  return
}

func.func @j_step_nsw(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^h(%c0, %c1 : i64, i64)
^h(%i: i64, %k: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^e
^b:
  %p = arith.addi %i, %k overflow<nsw> : i64
  %q = arith.addi %k, %c1 overflow<nsw> : i64
  cf.br ^h(%p, %q : i64, i64)
^e:
  return
}

func.func @j_collatz(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c3 = arith.constant 3 : i64
  cf.br ^h(%n : i64)
^h(%x: i64):
  %g = arith.cmpi ne, %x, %c1 : i64
  cf.cond_br %g, ^b, ^e
^b:
  %o = arith.andi %x, %c1 : i64
  %even = arith.cmpi eq, %o, %c0 : i64
  cf.cond_br %even, ^t, ^f
^t:
  %s = arith.shrui %x, %c1 : i64
  cf.br ^h(%s : i64)
^f:
  %m = arith.muli %x, %c3 : i64
  %a = arith.addi %m, %c1 : i64
  cf.br ^h(%a : i64)
^e:
  return
}

func.func @e_rect(%n: i64, %m: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^o(%c0 : i64)
^o(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : i64)
^in(%j: i64):
  %h = arith.cmpi slt, %j, %m : i64
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : i64
  cf.br ^in(%u : i64)
^l:
  %v = arith.addi %i, %c1 : i64
  cf.br ^o(%v : i64)
^x:
  return
}

func.func @e_tri(%n: i64, %m: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^o(%c0 : i64)
^o(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%i : i64)
^in(%j: i64):
  %h = arith.cmpi slt, %j, %m : i64
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : i64
  cf.br ^in(%u : i64)
^l:
  %v = arith.addi %i, %c1 : i64
  cf.br ^o(%v : i64)
^x:
  return
}

func.func @e_lex(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^h(%c0, %c0 : i64, i64)
^h(%i: i64, %j: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %p = arith.cmpi sgt, %j, %c0 : i64
  cf.cond_br %p, ^dec, ^inc
^dec:
  %d = arith.subi %j, %c1 : i64
  cf.br ^h(%i, %d : i64, i64)
^inc:
  %v = arith.addi %i, %c1 : i64
  cf.br ^h(%v, %v : i64, i64)
^x:
  return
}

func.func @t3_swap(%a: i64, %b: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^h(%a, %b : i64, i64)
^h(%x: i64, %y: i64):
  %g = arith.cmpi sgt, %x, %c0 : i64
  %h = arith.cmpi sgt, %y, %c0 : i64
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %d = arith.subi %y, %c1 : i64
  cf.br ^h(%d, %x : i64, i64)
^e:
  return
}

func.func @t3_two_step(%a: i64, %b: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c3 = arith.constant 3 : i64
  cf.br ^h(%a, %b : i64, i64)
^h(%x: i64, %y: i64):
  %g = arith.cmpi sgt, %x, %c0 : i64
  %h = arith.cmpi sgt, %y, %c0 : i64
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %side = arith.cmpi sgt, %x, %y : i64
  cf.cond_br %side, ^l, ^r
^l:
  %xl = arith.subi %x, %c1 : i64
  %yl = arith.addi %y, %c1 : i64
  cf.br ^h(%xl, %yl : i64, i64)
^r:
  %xr = arith.addi %x, %c1 : i64
  %yr = arith.subi %y, %c3 : i64
  cf.br ^h(%xr, %yr : i64, i64)
^e:
  return
}

func.func @t3_low(%a: i64, %b: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c3 = arith.constant 3 : i64
  %low = arith.constant 3074457345618258602 : i64
  cf.br ^h(%a, %b : i64, i64)
^h(%x: i64, %y: i64):
  %xs = arith.addi %x, %low : i64
  %ys = arith.addi %y, %low : i64
  %g = arith.cmpi sgt, %xs, %c0 : i64
  %h = arith.cmpi sgt, %ys, %c0 : i64
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %side = arith.cmpi sgt, %x, %y : i64
  cf.cond_br %side, ^l, ^r
^l:
  %xl = arith.subi %x, %c1 : i64
  %yl = arith.addi %y, %c1 : i64
  cf.br ^h(%xl, %yl : i64, i64)
^r:
  %xr = arith.addi %x, %c1 : i64
  %yr = arith.subi %y, %c3 : i64
  cf.br ^h(%xr, %yr : i64, i64)
^e:
  return
}

func.func @f_div(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c9 = arith.constant 5 : i64
  cf.br ^h(%n : i64)
^h(%x: i64):
  %g = arith.cmpi sgt, %x, %c0 : i64
  cf.cond_br %g, ^b, ^e
^b:
  %d = arith.subi %x, %c1 : i64
  %q = arith.divsi %c9, %d : i64
  cf.br ^h(%d : i64)
^e:
  return
}

func.func @f_dead_poison(%n: i64) -> i64 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %big = arith.addi %n, %c1 overflow<nsw> : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi ult, %i, %c1 : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return %big : i64
}

func.func private @unknown(i64) -> i64
func.func @i_external(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %v = call @unknown(%i) : (i64) -> i64
  %u = arith.addi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
}
func.func @helper(%v: i64, %s: i64) -> i64 {
  %r = arith.addi %v, %s : i64
  return %r : i64
}
func.func @i_inlined(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = call @helper(%i, %c1) : (i64, i64) -> i64
  cf.br ^h(%u : i64)
^x:
  return
}
func.func @i_recursive(%n: i64) -> i64 {
  %r = call @i_recursive(%n) : (i64) -> i64
  return %r : i64
}

func.func @m_two_exits(%n: i64, %k: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %e = arith.cmpi eq, %i, %k : i64
  cf.cond_br %e, ^y, ^l
^l:
  %u = arith.addi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
^y:
  return
}

func.func @m_switch(%n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.br ^h(%n : i64)
^h(%x: i64):
  cf.switch %x : i64, [default: ^d, 0: ^a, 1: ^a]
^d:
  %s = arith.cmpi slt, %x, %c0 : i64
  cf.cond_br %s, ^a, ^l
^l:
  %y = arith.subi %x, %c1 : i64
  cf.br ^h(%y : i64)
^a:
  return
}

func.func @s_step(%n: i64, %s: i64) {
  %c0 = arith.constant 0 : i64
  cf.br ^h(%c0 : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %s overflow<nsw> : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @s_bounds(%a: i64, %b: i64) {
  %c1 = arith.constant 1 : i64
  cf.br ^h(%a : i64)
^h(%i: i64):
  %g = arith.cmpi slt, %i, %b : i64
  cf.cond_br %g, ^l, ^x
^l:
  %u = arith.addi %i, %c1 : i64
  cf.br ^h(%u : i64)
^x:
  return
}

func.func @m_irreducible(%n: i64, %c: i1) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  cf.cond_br %c, ^a(%c0 : i64), ^b(%c0 : i64)
^a(%i: i64):
  %g = arith.cmpi slt, %i, %n : i64
  %u = arith.addi %i, %c1 : i64
  cf.cond_br %g, ^b(%u : i64), ^x
^b(%j: i64):
  %h = arith.cmpi slt, %j, %n : i64
  %v = arith.addi %j, %c1 : i64
  cf.cond_br %h, ^a(%v : i64), ^x
^x:
  return
}

