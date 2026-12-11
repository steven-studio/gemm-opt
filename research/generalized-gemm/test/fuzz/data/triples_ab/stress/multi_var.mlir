func.func @multi_var_4(%n: i8, %k: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %t0 = arith.addi %n, %k : i8
  %t1 = arith.addi %t0, %n : i8
  cf.br ^h(%c0, %n, %k, %n : i8, i8, i8, i8)
^h(%v0: i8, %v1: i8, %v2: i8, %v3: i8):
  %g = arith.cmpi ult, %v0, %t1 : i8
  cf.cond_br %g, ^try1, ^x
^try1:
  %p1 = arith.cmpi ne, %v1, %c0 : i8
  cf.cond_br %p1, ^step1, ^try2
^step1:
  %a1 = arith.addi %v0, %c1 : i8
  %d1 = arith.subi %v1, %c1 : i8
  cf.br ^h(%a1, %d1, %v2, %v3 : i8, i8, i8, i8)
^try2:
  %p2 = arith.cmpi ne, %v2, %c0 : i8
  cf.cond_br %p2, ^step2, ^try3
^step2:
  %a2 = arith.addi %v0, %c1 : i8
  %d2 = arith.subi %v2, %c1 : i8
  cf.br ^h(%a2, %v1, %d2, %v3 : i8, i8, i8, i8)
^try3:
  %p3 = arith.cmpi ne, %v3, %c0 : i8
  cf.cond_br %p3, ^step3, ^stall
^step3:
  %a3 = arith.addi %v0, %c1 : i8
  %d3 = arith.subi %v3, %c1 : i8
  cf.br ^h(%a3, %v1, %v2, %d3 : i8, i8, i8, i8)
^stall:
  cf.br ^h(%v0, %v1, %v2, %v3 : i8, i8, i8, i8)
^x:
  return
}
func.func @multi_var_6(%n: i8, %k: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %t0 = arith.addi %n, %k : i8
  %t1 = arith.addi %t0, %n : i8
  %t2 = arith.addi %t1, %k : i8
  %t3 = arith.addi %t2, %n : i8
  cf.br ^h(%c0, %n, %k, %n, %k, %n : i8, i8, i8, i8, i8, i8)
^h(%v0: i8, %v1: i8, %v2: i8, %v3: i8, %v4: i8, %v5: i8):
  %g = arith.cmpi ult, %v0, %t3 : i8
  cf.cond_br %g, ^try1, ^x
^try1:
  %p1 = arith.cmpi ne, %v1, %c0 : i8
  cf.cond_br %p1, ^step1, ^try2
^step1:
  %a1 = arith.addi %v0, %c1 : i8
  %d1 = arith.subi %v1, %c1 : i8
  cf.br ^h(%a1, %d1, %v2, %v3, %v4, %v5 : i8, i8, i8, i8, i8, i8)
^try2:
  %p2 = arith.cmpi ne, %v2, %c0 : i8
  cf.cond_br %p2, ^step2, ^try3
^step2:
  %a2 = arith.addi %v0, %c1 : i8
  %d2 = arith.subi %v2, %c1 : i8
  cf.br ^h(%a2, %v1, %d2, %v3, %v4, %v5 : i8, i8, i8, i8, i8, i8)
^try3:
  %p3 = arith.cmpi ne, %v3, %c0 : i8
  cf.cond_br %p3, ^step3, ^try4
^step3:
  %a3 = arith.addi %v0, %c1 : i8
  %d3 = arith.subi %v3, %c1 : i8
  cf.br ^h(%a3, %v1, %v2, %d3, %v4, %v5 : i8, i8, i8, i8, i8, i8)
^try4:
  %p4 = arith.cmpi ne, %v4, %c0 : i8
  cf.cond_br %p4, ^step4, ^try5
^step4:
  %a4 = arith.addi %v0, %c1 : i8
  %d4 = arith.subi %v4, %c1 : i8
  cf.br ^h(%a4, %v1, %v2, %v3, %d4, %v5 : i8, i8, i8, i8, i8, i8)
^try5:
  %p5 = arith.cmpi ne, %v5, %c0 : i8
  cf.cond_br %p5, ^step5, ^stall
^step5:
  %a5 = arith.addi %v0, %c1 : i8
  %d5 = arith.subi %v5, %c1 : i8
  cf.br ^h(%a5, %v1, %v2, %v3, %v4, %d5 : i8, i8, i8, i8, i8, i8)
^stall:
  cf.br ^h(%v0, %v1, %v2, %v3, %v4, %v5 : i8, i8, i8, i8, i8, i8)
^x:
  return
}
func.func @multi_var_8(%n: i8, %k: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %t0 = arith.addi %n, %k : i8
  %t1 = arith.addi %t0, %n : i8
  %t2 = arith.addi %t1, %k : i8
  %t3 = arith.addi %t2, %n : i8
  %t4 = arith.addi %t3, %k : i8
  %t5 = arith.addi %t4, %n : i8
  cf.br ^h(%c0, %n, %k, %n, %k, %n, %k, %n : i8, i8, i8, i8, i8, i8, i8, i8)
^h(%v0: i8, %v1: i8, %v2: i8, %v3: i8, %v4: i8, %v5: i8, %v6: i8, %v7: i8):
  %g = arith.cmpi ult, %v0, %t5 : i8
  cf.cond_br %g, ^try1, ^x
^try1:
  %p1 = arith.cmpi ne, %v1, %c0 : i8
  cf.cond_br %p1, ^step1, ^try2
^step1:
  %a1 = arith.addi %v0, %c1 : i8
  %d1 = arith.subi %v1, %c1 : i8
  cf.br ^h(%a1, %d1, %v2, %v3, %v4, %v5, %v6, %v7 : i8, i8, i8, i8, i8, i8, i8, i8)
^try2:
  %p2 = arith.cmpi ne, %v2, %c0 : i8
  cf.cond_br %p2, ^step2, ^try3
^step2:
  %a2 = arith.addi %v0, %c1 : i8
  %d2 = arith.subi %v2, %c1 : i8
  cf.br ^h(%a2, %v1, %d2, %v3, %v4, %v5, %v6, %v7 : i8, i8, i8, i8, i8, i8, i8, i8)
^try3:
  %p3 = arith.cmpi ne, %v3, %c0 : i8
  cf.cond_br %p3, ^step3, ^try4
^step3:
  %a3 = arith.addi %v0, %c1 : i8
  %d3 = arith.subi %v3, %c1 : i8
  cf.br ^h(%a3, %v1, %v2, %d3, %v4, %v5, %v6, %v7 : i8, i8, i8, i8, i8, i8, i8, i8)
^try4:
  %p4 = arith.cmpi ne, %v4, %c0 : i8
  cf.cond_br %p4, ^step4, ^try5
^step4:
  %a4 = arith.addi %v0, %c1 : i8
  %d4 = arith.subi %v4, %c1 : i8
  cf.br ^h(%a4, %v1, %v2, %v3, %d4, %v5, %v6, %v7 : i8, i8, i8, i8, i8, i8, i8, i8)
^try5:
  %p5 = arith.cmpi ne, %v5, %c0 : i8
  cf.cond_br %p5, ^step5, ^try6
^step5:
  %a5 = arith.addi %v0, %c1 : i8
  %d5 = arith.subi %v5, %c1 : i8
  cf.br ^h(%a5, %v1, %v2, %v3, %v4, %d5, %v6, %v7 : i8, i8, i8, i8, i8, i8, i8, i8)
^try6:
  %p6 = arith.cmpi ne, %v6, %c0 : i8
  cf.cond_br %p6, ^step6, ^try7
^step6:
  %a6 = arith.addi %v0, %c1 : i8
  %d6 = arith.subi %v6, %c1 : i8
  cf.br ^h(%a6, %v1, %v2, %v3, %v4, %v5, %d6, %v7 : i8, i8, i8, i8, i8, i8, i8, i8)
^try7:
  %p7 = arith.cmpi ne, %v7, %c0 : i8
  cf.cond_br %p7, ^step7, ^stall
^step7:
  %a7 = arith.addi %v0, %c1 : i8
  %d7 = arith.subi %v7, %c1 : i8
  cf.br ^h(%a7, %v1, %v2, %v3, %v4, %v5, %v6, %d7 : i8, i8, i8, i8, i8, i8, i8, i8)
^stall:
  cf.br ^h(%v0, %v1, %v2, %v3, %v4, %v5, %v6, %v7 : i8, i8, i8, i8, i8, i8, i8, i8)
^x:
  return
}
