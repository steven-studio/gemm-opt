#include <z3++.h>
#include <fstream>
#include <iostream>
#include <sstream>
int main(int argc, char **argv) {
  std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf();
  z3::context c;
  z3::expr_vector es = c.parse_string(ss.str().c_str());
  z3::goal g(c);
  for (unsigned i = 0; i < es.size(); ++i) g.add(es[i]);
  z3::params p(c); p.set("som", true); p.set("pull_cheap_ite", true); p.set("local_ctx", true);
  z3::tactic t = z3::tactic(c, "simplify") & z3::tactic(c, "propagate-values") & z3::tactic(c, "solve-eqs") &
                 z3::tactic(c, "elim-uncnstr") & z3::with(z3::tactic(c, "simplify"), p);
  z3::apply_result r = t(g);
  for (unsigned i = 0; i < r.size(); ++i) std::cout << r[i] << "\n";
}
