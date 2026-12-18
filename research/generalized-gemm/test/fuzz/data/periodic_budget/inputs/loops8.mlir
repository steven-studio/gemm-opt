func.func @a_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @a_nsw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 overflow<nsw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @a_le_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi sle, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @a_le_nsw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi sle, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 overflow<nsw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @b3_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @b3_nsw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 overflow<nsw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @b2_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @b2_nsw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 overflow<nsw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @c_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c2 = arith.constant 2 : i8
  %a = arith.constant 3 : i8
  %b = arith.constant 7 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i8
  %e = arith.cmpi eq, %r, %c0 : i8
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a : i8
  cf.br ^h(%p : i8)
^f:
  %q = arith.addi %i, %b : i8
  cf.br ^h(%q : i8)
^x:
  return
}

func.func @c_nsw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c2 = arith.constant 2 : i8
  %a = arith.constant 3 : i8
  %b = arith.constant 7 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i8
  %e = arith.cmpi eq, %r, %c0 : i8
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a overflow<nsw> : i8
  cf.br ^h(%p : i8)
^f:
  %q = arith.addi %i, %b overflow<nsw> : i8
  cf.br ^h(%q : i8)
^x:
  return
}

func.func @c4_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %mask = arith.constant 3 : i8
  %r0 = arith.constant 0 : i8
  %s0 = arith.constant 3 : i8
  %r1 = arith.constant 1 : i8
  %s1 = arith.constant 3 : i8
  %r2 = arith.constant 2 : i8
  %s2 = arith.constant 7 : i8
  %r3 = arith.constant 3 : i8
  %s3 = arith.constant 7 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i8
  %e0 = arith.cmpi eq, %low, %r0 : i8
  cf.cond_br %e0, ^b0, ^t1
^t1:
  %e1 = arith.cmpi eq, %low, %r1 : i8
  cf.cond_br %e1, ^b1, ^t2
^t2:
  %e2 = arith.cmpi eq, %low, %r2 : i8
  cf.cond_br %e2, ^b2, ^t3
^t3:
  cf.br ^b3
^b0:
  %u0 = arith.addi %i, %s0 : i8
  cf.br ^h(%u0 : i8)
^b1:
  %u1 = arith.addi %i, %s1 : i8
  cf.br ^h(%u1 : i8)
^b2:
  %u2 = arith.addi %i, %s2 : i8
  cf.br ^h(%u2 : i8)
^b3:
  %u3 = arith.addi %i, %s3 : i8
  cf.br ^h(%u3 : i8)
^x:
  return
}

func.func @c_le_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %mask = arith.constant 1 : i8
  %r0 = arith.constant 0 : i8
  %s0 = arith.constant 3 : i8
  %r1 = arith.constant 1 : i8
  %s1 = arith.constant 7 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi sle, %i, %n : i8
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i8
  %e0 = arith.cmpi eq, %low, %r0 : i8
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i8
  cf.br ^h(%u0 : i8)
^b1:
  %u1 = arith.addi %i, %s1 : i8
  cf.br ^h(%u1 : i8)
^x:
  return
}

func.func @c13_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %mask = arith.constant 1 : i8
  %r0 = arith.constant 0 : i8
  %s0 = arith.constant 1 : i8
  %r1 = arith.constant 1 : i8
  %s1 = arith.constant 3 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i8
  %e0 = arith.cmpi eq, %low, %r0 : i8
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i8
  cf.br ^h(%u0 : i8)
^b1:
  %u1 = arith.addi %i, %s1 : i8
  cf.br ^h(%u1 : i8)
^x:
  return
}

func.func @c17_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %mask = arith.constant 1 : i8
  %r0 = arith.constant 0 : i8
  %s0 = arith.constant 1 : i8
  %r1 = arith.constant 1 : i8
  %s1 = arith.constant 7 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i8
  %e0 = arith.cmpi eq, %low, %r0 : i8
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i8
  cf.br ^h(%u0 : i8)
^b1:
  %u1 = arith.addi %i, %s1 : i8
  cf.br ^h(%u1 : i8)
^x:
  return
}

func.func @c36_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %mask = arith.constant 1 : i8
  %r0 = arith.constant 0 : i8
  %s0 = arith.constant 3 : i8
  %r1 = arith.constant 1 : i8
  %s1 = arith.constant 6 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i8
  %e0 = arith.cmpi eq, %low, %r0 : i8
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i8
  cf.br ^h(%u0 : i8)
^b1:
  %u1 = arith.addi %i, %s1 : i8
  cf.br ^h(%u1 : i8)
^x:
  return
}

func.func @c5111_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %mask = arith.constant 3 : i8
  %r0 = arith.constant 0 : i8
  %s0 = arith.constant 5 : i8
  %r1 = arith.constant 1 : i8
  %s1 = arith.constant 1 : i8
  %r2 = arith.constant 2 : i8
  %s2 = arith.constant 1 : i8
  %r3 = arith.constant 3 : i8
  %s3 = arith.constant 1 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i8
  %e0 = arith.cmpi eq, %low, %r0 : i8
  cf.cond_br %e0, ^b0, ^t1
^t1:
  %e1 = arith.cmpi eq, %low, %r1 : i8
  cf.cond_br %e1, ^b1, ^t2
^t2:
  %e2 = arith.cmpi eq, %low, %r2 : i8
  cf.cond_br %e2, ^b2, ^t3
^t3:
  cf.br ^b3
^b0:
  %u0 = arith.addi %i, %s0 : i8
  cf.br ^h(%u0 : i8)
^b1:
  %u1 = arith.addi %i, %s1 : i8
  cf.br ^h(%u1 : i8)
^b2:
  %u2 = arith.addi %i, %s2 : i8
  cf.br ^h(%u2 : i8)
^b3:
  %u3 = arith.addi %i, %s3 : i8
  cf.br ^h(%u3 : i8)
^x:
  return
}

func.func @c_pos_odd(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c2 = arith.constant 2 : i8
  %a = arith.constant 7 : i8
  %b = arith.constant 3 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i8
  %c1 = arith.constant 1 : i8
  %e = arith.cmpi eq, %r, %c1 : i8
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a : i8
  cf.br ^h(%p : i8)
^f:
  %q = arith.addi %i, %b : i8
  cf.br ^h(%q : i8)
^x:
  return
}

func.func @d_dec(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%n : i8)
^h(%i: i8):
  %g = arith.cmpi sgt, %i, %c0 : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @d_dec_ge(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%n : i8)
^h(%i: i8):
  %g = arith.cmpi sge, %i, %c0 : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @d_dec3(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%n : i8)
^h(%i: i8):
  %g = arith.cmpi sgt, %i, %c0 : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @d_dec3_nsw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%n : i8)
^h(%i: i8):
  %g = arith.cmpi sgt, %i, %c0 : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 overflow<nsw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @g_u3(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi ult, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @g_u2(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi ult, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @g_ule(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi ule, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @g_uge0(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%n : i8)
^h(%i: i8):
  %g = arith.cmpi uge, %i, %c0 : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @g_dec3(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%n : i8)
^h(%i: i8):
  %g = arith.cmpi ugt, %i, %c0 : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @g_ne2(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%n : i8)
^h(%i: i8):
  %g = arith.cmpi ne, %i, %c0 : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c2 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @g_ne1(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi ne, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @g_nuw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi ult, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 overflow<nuw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @h_even(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %max : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i8
  cf.br ^h(%u : i8)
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

func.func @h_dbl_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c1 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %c2 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @j_dbl_nsw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c1 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %c2 overflow<nsw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @j_sq_nsw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %max = arith.constant 127 : i8
  cf.br ^h(%c2 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %i overflow<nsw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @j_halve(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%n : i8)
^h(%x: i8):
  %g = arith.cmpi sgt, %x, %c0 : i8
  cf.cond_br %g, ^b, ^e
^b:
  %o = arith.andi %x, %c1 : i8
  %odd = arith.cmpi eq, %o, %c1 : i8
  cf.cond_br %odd, ^t, ^f
^t:
  %d = arith.subi %x, %c1 : i8
  cf.br ^h(%d : i8)
^f:
  %s = arith.shrsi %x, %c1 : i8
  cf.br ^h(%s : i8)
^e:
  return
}

func.func @j_step_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0, %c1 : i8, i8)
^h(%i: i8, %k: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^e
^b:
  %p = arith.addi %i, %k : i8
  %q = arith.addi %k, %c1 : i8
  cf.br ^h(%p, %q : i8, i8)
^e:
  return
}

func.func @j_step_nsw(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0, %c1 : i8, i8)
^h(%i: i8, %k: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^e
^b:
  %p = arith.addi %i, %k overflow<nsw> : i8
  %q = arith.addi %k, %c1 overflow<nsw> : i8
  cf.br ^h(%p, %q : i8, i8)
^e:
  return
}

func.func @j_collatz(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  cf.br ^h(%n : i8)
^h(%x: i8):
  %g = arith.cmpi ne, %x, %c1 : i8
  cf.cond_br %g, ^b, ^e
^b:
  %o = arith.andi %x, %c1 : i8
  %even = arith.cmpi eq, %o, %c0 : i8
  cf.cond_br %even, ^t, ^f
^t:
  %s = arith.shrui %x, %c1 : i8
  cf.br ^h(%s : i8)
^f:
  %m = arith.muli %x, %c3 : i8
  %a = arith.addi %m, %c1 : i8
  cf.br ^h(%a : i8)
^e:
  return
}

func.func @e_rect(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : i8)
^in(%j: i8):
  %h = arith.cmpi slt, %j, %m : i8
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : i8
  cf.br ^in(%u : i8)
^l:
  %v = arith.addi %i, %c1 : i8
  cf.br ^o(%v : i8)
^x:
  return
}

func.func @e_tri(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%i : i8)
^in(%j: i8):
  %h = arith.cmpi slt, %j, %m : i8
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : i8
  cf.br ^in(%u : i8)
^l:
  %v = arith.addi %i, %c1 : i8
  cf.br ^o(%v : i8)
^x:
  return
}

func.func @e_lex(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0, %c0 : i8, i8)
^h(%i: i8, %j: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %p = arith.cmpi sgt, %j, %c0 : i8
  cf.cond_br %p, ^dec, ^inc
^dec:
  %d = arith.subi %j, %c1 : i8
  cf.br ^h(%i, %d : i8, i8)
^inc:
  %v = arith.addi %i, %c1 : i8
  cf.br ^h(%v, %v : i8, i8)
^x:
  return
}

func.func @t3_swap(%a: i8, %b: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%a, %b : i8, i8)
^h(%x: i8, %y: i8):
  %g = arith.cmpi sgt, %x, %c0 : i8
  %h = arith.cmpi sgt, %y, %c0 : i8
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %d = arith.subi %y, %c1 : i8
  cf.br ^h(%d, %x : i8, i8)
^e:
  return
}

func.func @t3_two_step(%a: i8, %b: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  cf.br ^h(%a, %b : i8, i8)
^h(%x: i8, %y: i8):
  %g = arith.cmpi sgt, %x, %c0 : i8
  %h = arith.cmpi sgt, %y, %c0 : i8
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %side = arith.cmpi sgt, %x, %y : i8
  cf.cond_br %side, ^l, ^r
^l:
  %xl = arith.subi %x, %c1 : i8
  %yl = arith.addi %y, %c1 : i8
  cf.br ^h(%xl, %yl : i8, i8)
^r:
  %xr = arith.addi %x, %c1 : i8
  %yr = arith.subi %y, %c3 : i8
  cf.br ^h(%xr, %yr : i8, i8)
^e:
  return
}

func.func @t3_low(%a: i8, %b: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  %low = arith.constant 42 : i8
  cf.br ^h(%a, %b : i8, i8)
^h(%x: i8, %y: i8):
  %xs = arith.addi %x, %low : i8
  %ys = arith.addi %y, %low : i8
  %g = arith.cmpi sgt, %xs, %c0 : i8
  %h = arith.cmpi sgt, %ys, %c0 : i8
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %side = arith.cmpi sgt, %x, %y : i8
  cf.cond_br %side, ^l, ^r
^l:
  %xl = arith.subi %x, %c1 : i8
  %yl = arith.addi %y, %c1 : i8
  cf.br ^h(%xl, %yl : i8, i8)
^r:
  %xr = arith.addi %x, %c1 : i8
  %yr = arith.subi %y, %c3 : i8
  cf.br ^h(%xr, %yr : i8, i8)
^e:
  return
}

func.func @f_div(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c9 = arith.constant 5 : i8
  cf.br ^h(%n : i8)
^h(%x: i8):
  %g = arith.cmpi sgt, %x, %c0 : i8
  cf.cond_br %g, ^b, ^e
^b:
  %d = arith.subi %x, %c1 : i8
  %q = arith.divsi %c9, %d : i8
  cf.br ^h(%d : i8)
^e:
  return
}

func.func @f_dead_poison(%n: i8) -> i8 {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %big = arith.addi %n, %c1 overflow<nsw> : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi ult, %i, %c1 : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return %big : i8
}

func.func private @unknown(i8) -> i8
func.func @i_external(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %v = call @unknown(%i) : (i8) -> i8
  %u = arith.addi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
}
func.func @helper(%v: i8, %s: i8) -> i8 {
  %r = arith.addi %v, %s : i8
  return %r : i8
}
func.func @i_inlined(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = call @helper(%i, %c1) : (i8, i8) -> i8
  cf.br ^h(%u : i8)
^x:
  return
}
func.func @i_recursive(%n: i8) -> i8 {
  %r = call @i_recursive(%n) : (i8) -> i8
  return %r : i8
}

func.func @m_two_exits(%n: i8, %k: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %e = arith.cmpi eq, %i, %k : i8
  cf.cond_br %e, ^y, ^l
^l:
  %u = arith.addi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
^y:
  return
}

func.func @m_switch(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%n : i8)
^h(%x: i8):
  cf.switch %x : i8, [default: ^d, 0: ^a, 1: ^a]
^d:
  %s = arith.cmpi slt, %x, %c0 : i8
  cf.cond_br %s, ^a, ^l
^l:
  %y = arith.subi %x, %c1 : i8
  cf.br ^h(%y : i8)
^a:
  return
}

func.func @s_step(%n: i8, %s: i8) {
  %c0 = arith.constant 0 : i8
  cf.br ^h(%c0 : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %s overflow<nsw> : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @s_bounds(%a: i8, %b: i8) {
  %c1 = arith.constant 1 : i8
  cf.br ^h(%a : i8)
^h(%i: i8):
  %g = arith.cmpi slt, %i, %b : i8
  cf.cond_br %g, ^l, ^x
^l:
  %u = arith.addi %i, %c1 : i8
  cf.br ^h(%u : i8)
^x:
  return
}

func.func @m_irreducible(%n: i8, %c: i1) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.cond_br %c, ^a(%c0 : i8), ^b(%c0 : i8)
^a(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  %u = arith.addi %i, %c1 : i8
  cf.cond_br %g, ^b(%u : i8), ^x
^b(%j: i8):
  %h = arith.cmpi slt, %j, %n : i8
  %v = arith.addi %j, %c1 : i8
  cf.cond_br %h, ^a(%v : i8), ^x
^x:
  return
}

