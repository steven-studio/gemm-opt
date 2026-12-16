#include <z3++.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
int main(int argc, char **argv) {
  unsigned timeout = std::stoul(argv[1]);
  for (int i = 2; i < argc; ++i) {
    std::ifstream f(argv[i]); std::stringstream ss; ss << f.rdbuf();
    z3::context c; z3::solver s(c); z3::params p(c);
    p.set("timeout", timeout); p.set("rlimit", 0u); s.set(p);
    s.from_string(ss.str().c_str());
    auto t0 = std::chrono::steady_clock::now();
    auto r = s.check();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    unsigned long rl = 0; auto st = s.statistics();
    for (unsigned k = 0; k < st.size(); ++k) if (st.key(k) == "rlimit count") rl = st.is_uint(k) ? st.uint_value(k) : (unsigned long)st.double_value(k);
    std::cout << argv[i] << " " << (r == z3::sat ? "SAT" : r == z3::unsat ? "UNSAT" : "UNKNOWN") << " " << ms << " ms rlimit=" << rl << "\n";
  }
}
