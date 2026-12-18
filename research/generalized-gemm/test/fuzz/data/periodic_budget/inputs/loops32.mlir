func.func @a_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @a_nsw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 overflow<nsw> : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @a_le_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi sle, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @a_le_nsw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi sle, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 overflow<nsw> : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @b3_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @b3_nsw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 overflow<nsw> : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @b2_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @b2_nsw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 overflow<nsw> : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @c_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c2 = arith.constant 2 : i32
  %a = arith.constant 3 : i32
  %b = arith.constant 7 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i32
  %e = arith.cmpi eq, %r, %c0 : i32
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a : i32
  cf.br ^h(%p : i32)
^f:
  %q = arith.addi %i, %b : i32
  cf.br ^h(%q : i32)
^x:
  return
}

func.func @c_nsw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c2 = arith.constant 2 : i32
  %a = arith.constant 3 : i32
  %b = arith.constant 7 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i32
  %e = arith.cmpi eq, %r, %c0 : i32
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a overflow<nsw> : i32
  cf.br ^h(%p : i32)
^f:
  %q = arith.addi %i, %b overflow<nsw> : i32
  cf.br ^h(%q : i32)
^x:
  return
}

func.func @c4_wrap(%n: i32) {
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

func.func @c_le_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %mask = arith.constant 1 : i32
  %r0 = arith.constant 0 : i32
  %s0 = arith.constant 3 : i32
  %r1 = arith.constant 1 : i32
  %s1 = arith.constant 7 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi sle, %i, %n : i32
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

func.func @c13_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %mask = arith.constant 1 : i32
  %r0 = arith.constant 0 : i32
  %s0 = arith.constant 1 : i32
  %r1 = arith.constant 1 : i32
  %s1 = arith.constant 3 : i32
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

func.func @c17_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %mask = arith.constant 1 : i32
  %r0 = arith.constant 0 : i32
  %s0 = arith.constant 1 : i32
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

func.func @c36_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %mask = arith.constant 1 : i32
  %r0 = arith.constant 0 : i32
  %s0 = arith.constant 3 : i32
  %r1 = arith.constant 1 : i32
  %s1 = arith.constant 6 : i32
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

func.func @c5111_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %mask = arith.constant 3 : i32
  %r0 = arith.constant 0 : i32
  %s0 = arith.constant 5 : i32
  %r1 = arith.constant 1 : i32
  %s1 = arith.constant 1 : i32
  %r2 = arith.constant 2 : i32
  %s2 = arith.constant 1 : i32
  %r3 = arith.constant 3 : i32
  %s3 = arith.constant 1 : i32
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

func.func @c_pos_odd(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c2 = arith.constant 2 : i32
  %a = arith.constant 7 : i32
  %b = arith.constant 3 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^body, ^x
^body:
  %r = arith.remsi %i, %c2 : i32
  %c1 = arith.constant 1 : i32
  %e = arith.cmpi eq, %r, %c1 : i32
  cf.cond_br %e, ^t, ^f
^t:
  %p = arith.addi %i, %a : i32
  cf.br ^h(%p : i32)
^f:
  %q = arith.addi %i, %b : i32
  cf.br ^h(%q : i32)
^x:
  return
}

func.func @d_dec(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%n : i32)
^h(%i: i32):
  %g = arith.cmpi sgt, %i, %c0 : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @d_dec_ge(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%n : i32)
^h(%i: i32):
  %g = arith.cmpi sge, %i, %c0 : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @d_dec3(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%n : i32)
^h(%i: i32):
  %g = arith.cmpi sgt, %i, %c0 : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @d_dec3_nsw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%n : i32)
^h(%i: i32):
  %g = arith.cmpi sgt, %i, %c0 : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 overflow<nsw> : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @g_u3(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi ult, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @g_u2(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi ult, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @g_ule(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi ule, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @g_uge0(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%n : i32)
^h(%i: i32):
  %g = arith.cmpi uge, %i, %c0 : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @g_dec3(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%n : i32)
^h(%i: i32):
  %g = arith.cmpi ugt, %i, %c0 : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c3 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @g_ne2(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%n : i32)
^h(%i: i32):
  %g = arith.cmpi ne, %i, %c0 : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.subi %i, %c2 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @g_ne1(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi ne, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @g_nuw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi ult, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c3 overflow<nuw> : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @h_even(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %max : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c2 : i32
  cf.br ^h(%u : i32)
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

func.func @h_dbl_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c1 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %c2 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @j_dbl_nsw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c1 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %c2 overflow<nsw> : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @j_sq_nsw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c7 = arith.constant 7 : i32
  %max = arith.constant 2147483647 : i32
  cf.br ^h(%c2 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.muli %i, %i overflow<nsw> : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @j_halve(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%n : i32)
^h(%x: i32):
  %g = arith.cmpi sgt, %x, %c0 : i32
  cf.cond_br %g, ^b, ^e
^b:
  %o = arith.andi %x, %c1 : i32
  %odd = arith.cmpi eq, %o, %c1 : i32
  cf.cond_br %odd, ^t, ^f
^t:
  %d = arith.subi %x, %c1 : i32
  cf.br ^h(%d : i32)
^f:
  %s = arith.shrsi %x, %c1 : i32
  cf.br ^h(%s : i32)
^e:
  return
}

func.func @j_step_wrap(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0, %c1 : i32, i32)
^h(%i: i32, %k: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^e
^b:
  %p = arith.addi %i, %k : i32
  %q = arith.addi %k, %c1 : i32
  cf.br ^h(%p, %q : i32, i32)
^e:
  return
}

func.func @j_step_nsw(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0, %c1 : i32, i32)
^h(%i: i32, %k: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^e
^b:
  %p = arith.addi %i, %k overflow<nsw> : i32
  %q = arith.addi %k, %c1 overflow<nsw> : i32
  cf.br ^h(%p, %q : i32, i32)
^e:
  return
}

func.func @j_collatz(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  cf.br ^h(%n : i32)
^h(%x: i32):
  %g = arith.cmpi ne, %x, %c1 : i32
  cf.cond_br %g, ^b, ^e
^b:
  %o = arith.andi %x, %c1 : i32
  %even = arith.cmpi eq, %o, %c0 : i32
  cf.cond_br %even, ^t, ^f
^t:
  %s = arith.shrui %x, %c1 : i32
  cf.br ^h(%s : i32)
^f:
  %m = arith.muli %x, %c3 : i32
  %a = arith.addi %m, %c1 : i32
  cf.br ^h(%a : i32)
^e:
  return
}

func.func @e_rect(%n: i32, %m: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^o(%c0 : i32)
^o(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : i32)
^in(%j: i32):
  %h = arith.cmpi slt, %j, %m : i32
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : i32
  cf.br ^in(%u : i32)
^l:
  %v = arith.addi %i, %c1 : i32
  cf.br ^o(%v : i32)
^x:
  return
}

func.func @e_tri(%n: i32, %m: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^o(%c0 : i32)
^o(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%i : i32)
^in(%j: i32):
  %h = arith.cmpi slt, %j, %m : i32
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : i32
  cf.br ^in(%u : i32)
^l:
  %v = arith.addi %i, %c1 : i32
  cf.br ^o(%v : i32)
^x:
  return
}

func.func @e_lex(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0, %c0 : i32, i32)
^h(%i: i32, %j: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %p = arith.cmpi sgt, %j, %c0 : i32
  cf.cond_br %p, ^dec, ^inc
^dec:
  %d = arith.subi %j, %c1 : i32
  cf.br ^h(%i, %d : i32, i32)
^inc:
  %v = arith.addi %i, %c1 : i32
  cf.br ^h(%v, %v : i32, i32)
^x:
  return
}

func.func @t3_swap(%a: i32, %b: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%a, %b : i32, i32)
^h(%x: i32, %y: i32):
  %g = arith.cmpi sgt, %x, %c0 : i32
  %h = arith.cmpi sgt, %y, %c0 : i32
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %d = arith.subi %y, %c1 : i32
  cf.br ^h(%d, %x : i32, i32)
^e:
  return
}

func.func @t3_two_step(%a: i32, %b: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  cf.br ^h(%a, %b : i32, i32)
^h(%x: i32, %y: i32):
  %g = arith.cmpi sgt, %x, %c0 : i32
  %h = arith.cmpi sgt, %y, %c0 : i32
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %side = arith.cmpi sgt, %x, %y : i32
  cf.cond_br %side, ^l, ^r
^l:
  %xl = arith.subi %x, %c1 : i32
  %yl = arith.addi %y, %c1 : i32
  cf.br ^h(%xl, %yl : i32, i32)
^r:
  %xr = arith.addi %x, %c1 : i32
  %yr = arith.subi %y, %c3 : i32
  cf.br ^h(%xr, %yr : i32, i32)
^e:
  return
}

func.func @t3_low(%a: i32, %b: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %low = arith.constant 715827882 : i32
  cf.br ^h(%a, %b : i32, i32)
^h(%x: i32, %y: i32):
  %xs = arith.addi %x, %low : i32
  %ys = arith.addi %y, %low : i32
  %g = arith.cmpi sgt, %xs, %c0 : i32
  %h = arith.cmpi sgt, %ys, %c0 : i32
  %both = arith.andi %g, %h : i1
  cf.cond_br %both, ^b, ^e
^b:
  %side = arith.cmpi sgt, %x, %y : i32
  cf.cond_br %side, ^l, ^r
^l:
  %xl = arith.subi %x, %c1 : i32
  %yl = arith.addi %y, %c1 : i32
  cf.br ^h(%xl, %yl : i32, i32)
^r:
  %xr = arith.addi %x, %c1 : i32
  %yr = arith.subi %y, %c3 : i32
  cf.br ^h(%xr, %yr : i32, i32)
^e:
  return
}

func.func @f_div(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c9 = arith.constant 5 : i32
  cf.br ^h(%n : i32)
^h(%x: i32):
  %g = arith.cmpi sgt, %x, %c0 : i32
  cf.cond_br %g, ^b, ^e
^b:
  %d = arith.subi %x, %c1 : i32
  %q = arith.divsi %c9, %d : i32
  cf.br ^h(%d : i32)
^e:
  return
}

func.func @f_dead_poison(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %big = arith.addi %n, %c1 overflow<nsw> : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi ult, %i, %c1 : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return %big : i32
}

func.func private @unknown(i32) -> i32
func.func @i_external(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %v = call @unknown(%i) : (i32) -> i32
  %u = arith.addi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}
func.func @helper(%v: i32, %s: i32) -> i32 {
  %r = arith.addi %v, %s : i32
  return %r : i32
}
func.func @i_inlined(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = call @helper(%i, %c1) : (i32, i32) -> i32
  cf.br ^h(%u : i32)
^x:
  return
}
func.func @i_recursive(%n: i32) -> i32 {
  %r = call @i_recursive(%n) : (i32) -> i32
  return %r : i32
}

func.func @m_two_exits(%n: i32, %k: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %e = arith.cmpi eq, %i, %k : i32
  cf.cond_br %e, ^y, ^l
^l:
  %u = arith.addi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
^y:
  return
}

func.func @m_switch(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%n : i32)
^h(%x: i32):
  cf.switch %x : i32, [default: ^d, 0: ^a, 1: ^a]
^d:
  %s = arith.cmpi slt, %x, %c0 : i32
  cf.cond_br %s, ^a, ^l
^l:
  %y = arith.subi %x, %c1 : i32
  cf.br ^h(%y : i32)
^a:
  return
}

func.func @s_step(%n: i32, %s: i32) {
  %c0 = arith.constant 0 : i32
  cf.br ^h(%c0 : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  cf.cond_br %g, ^b, ^x
^b:
  %u = arith.addi %i, %s overflow<nsw> : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @s_bounds(%a: i32, %b: i32) {
  %c1 = arith.constant 1 : i32
  cf.br ^h(%a : i32)
^h(%i: i32):
  %g = arith.cmpi slt, %i, %b : i32
  cf.cond_br %g, ^l, ^x
^l:
  %u = arith.addi %i, %c1 : i32
  cf.br ^h(%u : i32)
^x:
  return
}

func.func @m_irreducible(%n: i32, %c: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.cond_br %c, ^a(%c0 : i32), ^b(%c0 : i32)
^a(%i: i32):
  %g = arith.cmpi slt, %i, %n : i32
  %u = arith.addi %i, %c1 : i32
  cf.cond_br %g, ^b(%u : i32), ^x
^b(%j: i32):
  %h = arith.cmpi slt, %j, %n : i32
  %v = arith.addi %j, %c1 : i32
  cf.cond_br %h, ^a(%v : i32), ^x
^x:
  return
}

