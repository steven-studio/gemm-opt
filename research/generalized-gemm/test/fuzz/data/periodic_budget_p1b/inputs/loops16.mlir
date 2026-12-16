func.func @a_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @a_nsw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 overflow<nsw> : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @a_le_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi sle, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @a_le_nsw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi sle, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 overflow<nsw> : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @b3_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @b3_nsw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 overflow<nsw> : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @b2_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @b2_nsw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 overflow<nsw> : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @c_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c2 = arith.constant 2 : i16
  %a = arith.constant 3 : i16
  %b = arith.constant 7 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i16
  %e = arith.cmpi eq, %r, %c0 : i16
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a : i16
  cf.br ^h(%p : i16)
^f:
  %q = arith.addi %i, %b : i16
  cf.br ^h(%q : i16)
^x:
  return
}

func.func @c_nsw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c2 = arith.constant 2 : i16
  %a = arith.constant 3 : i16
  %b = arith.constant 7 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i16
  %e = arith.cmpi eq, %r, %c0 : i16
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a overflow<nsw> : i16
  cf.br ^h(%p : i16)
^f:
  %q = arith.addi %i, %b overflow<nsw> : i16
  cf.br ^h(%q : i16)
^x:
  return
}

func.func @c4_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %mask = arith.constant 3 : i16
  %r0 = arith.constant 0 : i16
  %s0 = arith.constant 3 : i16
  %r1 = arith.constant 1 : i16
  %s1 = arith.constant 3 : i16
  %r2 = arith.constant 2 : i16
  %s2 = arith.constant 7 : i16
  %r3 = arith.constant 3 : i16
  %s3 = arith.constant 7 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i16
  %e0 = arith.cmpi eq, %low, %r0 : i16
  cf.cond_br %e0, ^b0, ^t1
^t1:
  %e1 = arith.cmpi eq, %low, %r1 : i16
  cf.cond_br %e1, ^b1, ^t2
^t2:
  %e2 = arith.cmpi eq, %low, %r2 : i16
  cf.cond_br %e2, ^b2, ^t3
^t3:
  cf.br ^b3
^b0:
  %u0 = arith.addi %i, %s0 : i16
  cf.br ^h(%u0 : i16)
^b1:
  %u1 = arith.addi %i, %s1 : i16
  cf.br ^h(%u1 : i16)
^b2:
  %u2 = arith.addi %i, %s2 : i16
  cf.br ^h(%u2 : i16)
^b3:
  %u3 = arith.addi %i, %s3 : i16
  cf.br ^h(%u3 : i16)
^x:
  return
}

func.func @c_le_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %mask = arith.constant 1 : i16
  %r0 = arith.constant 0 : i16
  %s0 = arith.constant 3 : i16
  %r1 = arith.constant 1 : i16
  %s1 = arith.constant 7 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi sle, %i, %n : i16
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i16
  %e0 = arith.cmpi eq, %low, %r0 : i16
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i16
  cf.br ^h(%u0 : i16)
^b1:
  %u1 = arith.addi %i, %s1 : i16
  cf.br ^h(%u1 : i16)
^x:
  return
}

func.func @c13_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %mask = arith.constant 1 : i16
  %r0 = arith.constant 0 : i16
  %s0 = arith.constant 1 : i16
  %r1 = arith.constant 1 : i16
  %s1 = arith.constant 3 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i16
  %e0 = arith.cmpi eq, %low, %r0 : i16
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i16
  cf.br ^h(%u0 : i16)
^b1:
  %u1 = arith.addi %i, %s1 : i16
  cf.br ^h(%u1 : i16)
^x:
  return
}

func.func @c17_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %mask = arith.constant 1 : i16
  %r0 = arith.constant 0 : i16
  %s0 = arith.constant 1 : i16
  %r1 = arith.constant 1 : i16
  %s1 = arith.constant 7 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i16
  %e0 = arith.cmpi eq, %low, %r0 : i16
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i16
  cf.br ^h(%u0 : i16)
^b1:
  %u1 = arith.addi %i, %s1 : i16
  cf.br ^h(%u1 : i16)
^x:
  return
}

func.func @c36_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %mask = arith.constant 1 : i16
  %r0 = arith.constant 0 : i16
  %s0 = arith.constant 3 : i16
  %r1 = arith.constant 1 : i16
  %s1 = arith.constant 6 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i16
  %e0 = arith.cmpi eq, %low, %r0 : i16
  cf.cond_br %e0, ^b0, ^t1
^t1:
  cf.br ^b1
^b0:
  %u0 = arith.addi %i, %s0 : i16
  cf.br ^h(%u0 : i16)
^b1:
  %u1 = arith.addi %i, %s1 : i16
  cf.br ^h(%u1 : i16)
^x:
  return
}

func.func @c5111_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %mask = arith.constant 3 : i16
  %r0 = arith.constant 0 : i16
  %s0 = arith.constant 5 : i16
  %r1 = arith.constant 1 : i16
  %s1 = arith.constant 1 : i16
  %r2 = arith.constant 2 : i16
  %s2 = arith.constant 1 : i16
  %r3 = arith.constant 3 : i16
  %s3 = arith.constant 1 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^t0, ^x
^t0:
  %low = arith.andi %i, %mask : i16
  %e0 = arith.cmpi eq, %low, %r0 : i16
  cf.cond_br %e0, ^b0, ^t1
^t1:
  %e1 = arith.cmpi eq, %low, %r1 : i16
  cf.cond_br %e1, ^b1, ^t2
^t2:
  %e2 = arith.cmpi eq, %low, %r2 : i16
  cf.cond_br %e2, ^b2, ^t3
^t3:
  cf.br ^b3
^b0:
  %u0 = arith.addi %i, %s0 : i16
  cf.br ^h(%u0 : i16)
^b1:
  %u1 = arith.addi %i, %s1 : i16
  cf.br ^h(%u1 : i16)
^b2:
  %u2 = arith.addi %i, %s2 : i16
  cf.br ^h(%u2 : i16)
^b3:
  %u3 = arith.addi %i, %s3 : i16
  cf.br ^h(%u3 : i16)
^x:
  return
}

func.func @c_pos_odd(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c2 = arith.constant 2 : i16
  %a = arith.constant 7 : i16
  %b = arith.constant 3 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i16
  %c1 = arith.constant 1 : i16
  %e = arith.cmpi eq, %r, %c1 : i16
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a : i16
  cf.br ^h(%p : i16)
^f:
  %q = arith.addi %i, %b : i16
  cf.br ^h(%q : i16)
^x:
  return
}

func.func @d_dec(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%n : i16)
^h(%i: i16):
  %g = arith.cmpi sgt, %i, %c0 : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @d_dec_ge(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%n : i16)
^h(%i: i16):
  %g = arith.cmpi sge, %i, %c0 : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @d_dec3(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%n : i16)
^h(%i: i16):
  %g = arith.cmpi sgt, %i, %c0 : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @d_dec3_nsw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%n : i16)
^h(%i: i16):
  %g = arith.cmpi sgt, %i, %c0 : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 overflow<nsw> : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @g_u3(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi ult, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @g_u2(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi ult, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @g_ule(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi ule, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @g_uge0(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%n : i16)
^h(%i: i16):
  %g = arith.cmpi uge, %i, %c0 : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @g_dec3(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%n : i16)
^h(%i: i16):
  %g = arith.cmpi ugt, %i, %c0 : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @g_ne2(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%n : i16)
^h(%i: i16):
  %g = arith.cmpi ne, %i, %c0 : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c2 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @g_ne1(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi ne, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @g_nuw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi ult, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 overflow<nuw> : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @h_even(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %max : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i16
  cf.br ^h(%u : i16)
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

func.func @h_dbl_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c1 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %c2 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @j_dbl_nsw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c1 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %c2 overflow<nsw> : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @j_sq_nsw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c2 = arith.constant 2 : i16
  %c3 = arith.constant 3 : i16
  %c7 = arith.constant 7 : i16
  %max = arith.constant 32767 : i16
  cf.br ^h(%c2 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %i overflow<nsw> : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @j_halve(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^h(%n : i16)
^h(%x: i16):
  %g = arith.cmpi sgt, %x, %c0 : i16
  cf.cond_br %g, ^b, ^e
^b:
  %o = arith.andi %x, %c1 : i16
  %odd = arith.cmpi eq, %o, %c1 : i16
  cf.cond_br %odd, ^t, ^f
^t:
  %d = arith.subi %x, %c1 : i16
  cf.br ^h(%d : i16)
^f:
  %s = arith.shrsi %x, %c1 : i16
  cf.br ^h(%s : i16)
^e:
  return
}

func.func @j_step_wrap(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^h(%c0, %c1 : i16, i16)
^h(%i: i16, %k: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^e
^b:
  %p = arith.addi %i, %k : i16
  %q = arith.addi %k, %c1 : i16
  cf.br ^h(%p, %q : i16, i16)
^e:
  return
}

func.func @j_step_nsw(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^h(%c0, %c1 : i16, i16)
^h(%i: i16, %k: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^e
^b:
  %p = arith.addi %i, %k overflow<nsw> : i16
  %q = arith.addi %k, %c1 overflow<nsw> : i16
  cf.br ^h(%p, %q : i16, i16)
^e:
  return
}

func.func @j_collatz(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c3 = arith.constant 3 : i16
  cf.br ^h(%n : i16)
^h(%x: i16):
  %g = arith.cmpi ne, %x, %c1 : i16
  cf.cond_br %g, ^b, ^e
^b:
  %o = arith.andi %x, %c1 : i16
  %even = arith.cmpi eq, %o, %c0 : i16
  cf.cond_br %even, ^t, ^f
^t:
  %s = arith.shrui %x, %c1 : i16
  cf.br ^h(%s : i16)
^f:
  %m = arith.muli %x, %c3 : i16
  %a = arith.addi %m, %c1 : i16
  cf.br ^h(%a : i16)
^e:
  return
}

func.func @e_rect(%n: i16, %m: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^o(%c0 : i16)
^o(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : i16)
^in(%j: i16):
  %h = arith.cmpi slt, %j, %m : i16
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : i16
  cf.br ^in(%u : i16)
^l:
  %v = arith.addi %i, %c1 : i16
  cf.br ^o(%v : i16)
^x:
  return
}

func.func @e_tri(%n: i16, %m: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^o(%c0 : i16)
^o(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%i : i16)
^in(%j: i16):
  %h = arith.cmpi slt, %j, %m : i16
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : i16
  cf.br ^in(%u : i16)
^l:
  %v = arith.addi %i, %c1 : i16
  cf.br ^o(%v : i16)
^x:
  return
}

func.func @e_lex(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^h(%c0, %c0 : i16, i16)
^h(%i: i16, %j: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %p = arith.cmpi sgt, %j, %c0 : i16
  cf.cond_br %p, ^dec, ^inc
^dec:
  %d = arith.subi %j, %c1 : i16
  cf.br ^h(%i, %d : i16, i16)
^inc:
  %v = arith.addi %i, %c1 : i16
  cf.br ^h(%v, %v : i16, i16)
^x:
  return
}

func.func @t3_swap(%a: i16, %b: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^h(%a, %b : i16, i16)
^h(%x: i16, %y: i16):
  %g = arith.cmpi sgt, %x, %c0 : i16
  %h = arith.cmpi sgt, %y, %c0 : i16
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %d = arith.subi %y, %c1 : i16
  cf.br ^h(%d, %x : i16, i16)
^e:
  return
}

func.func @t3_two_step(%a: i16, %b: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c3 = arith.constant 3 : i16
  cf.br ^h(%a, %b : i16, i16)
^h(%x: i16, %y: i16):
  %g = arith.cmpi sgt, %x, %c0 : i16
  %h = arith.cmpi sgt, %y, %c0 : i16
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %side = arith.cmpi sgt, %x, %y : i16
  cf.cond_br %side, ^l, ^r
^l:
  %xl = arith.subi %x, %c1 : i16
  %yl = arith.addi %y, %c1 : i16
  cf.br ^h(%xl, %yl : i16, i16)
^r:
  %xr = arith.addi %x, %c1 : i16
  %yr = arith.subi %y, %c3 : i16
  cf.br ^h(%xr, %yr : i16, i16)
^e:
  return
}

func.func @t3_low(%a: i16, %b: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c3 = arith.constant 3 : i16
  %low = arith.constant 10922 : i16
  cf.br ^h(%a, %b : i16, i16)
^h(%x: i16, %y: i16):
  %xs = arith.addi %x, %low : i16
  %ys = arith.addi %y, %low : i16
  %g = arith.cmpi sgt, %xs, %c0 : i16
  %h = arith.cmpi sgt, %ys, %c0 : i16
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %side = arith.cmpi sgt, %x, %y : i16
  cf.cond_br %side, ^l, ^r
^l:
  %xl = arith.subi %x, %c1 : i16
  %yl = arith.addi %y, %c1 : i16
  cf.br ^h(%xl, %yl : i16, i16)
^r:
  %xr = arith.addi %x, %c1 : i16
  %yr = arith.subi %y, %c3 : i16
  cf.br ^h(%xr, %yr : i16, i16)
^e:
  return
}

func.func @f_div(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %c9 = arith.constant 5 : i16
  cf.br ^h(%n : i16)
^h(%x: i16):
  %g = arith.cmpi sgt, %x, %c0 : i16
  cf.cond_br %g, ^b, ^e
^b:
  %d = arith.subi %x, %c1 : i16
  %q = arith.divsi %c9, %d : i16
  cf.br ^h(%d : i16)
^e:
  return
}

func.func @f_dead_poison(%n: i16) -> i16 {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %big = arith.addi %n, %c1 overflow<nsw> : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi ult, %i, %c1 : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return %big : i16
}

func.func private @unknown(i16) -> i16
func.func @i_external(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %v = call @unknown(%i) : (i16) -> i16
  %u = arith.addi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
}
func.func @helper(%v: i16, %s: i16) -> i16 {
  %r = arith.addi %v, %s : i16
  return %r : i16
}
func.func @i_inlined(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = call @helper(%i, %c1) : (i16, i16) -> i16
  cf.br ^h(%u : i16)
^x:
  return
}
func.func @i_recursive(%n: i16) -> i16 {
  %r = call @i_recursive(%n) : (i16) -> i16
  return %r : i16
}

func.func @m_two_exits(%n: i16, %k: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %e = arith.cmpi eq, %i, %k : i16
  cf.cond_br %e, ^y, ^l
^l:
  %u = arith.addi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
^y:
  return
}

func.func @m_switch(%n: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.br ^h(%n : i16)
^h(%x: i16):
  cf.switch %x : i16, [default: ^d, 0: ^a, 1: ^a]
^d:
  %s = arith.cmpi slt, %x, %c0 : i16
  cf.cond_br %s, ^a, ^l
^l:
  %y = arith.subi %x, %c1 : i16
  cf.br ^h(%y : i16)
^a:
  return
}

func.func @s_step(%n: i16, %s: i16) {
  %c0 = arith.constant 0 : i16
  cf.br ^h(%c0 : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %s overflow<nsw> : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @s_bounds(%a: i16, %b: i16) {
  %c1 = arith.constant 1 : i16
  cf.br ^h(%a : i16)
^h(%i: i16):
  %g = arith.cmpi slt, %i, %b : i16
  cf.cond_br %g, ^l, ^x
^l:
  %u = arith.addi %i, %c1 : i16
  cf.br ^h(%u : i16)
^x:
  return
}

func.func @m_irreducible(%n: i16, %c: i1) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  cf.cond_br %c, ^a(%c0 : i16), ^b(%c0 : i16)
^a(%i: i16):
  %g = arith.cmpi slt, %i, %n : i16
  %u = arith.addi %i, %c1 : i16
  cf.cond_br %g, ^b(%u : i16), ^x
^b(%j: i16):
  %h = arith.cmpi slt, %j, %n : i16
  %v = arith.addi %j, %c1 : i16
  cf.cond_br %h, ^a(%v : i16), ^x
^x:
  return
}

