// The meaning of the rule table's expressions (GemmOpt/RewriteRuleSpec.h), as Z3 terms: one
// case per operator, at an index width, an element type and a search bound.
#ifndef GEMM_RULE_VERIFIER_SPEC_TRANSLATOR_H
#define GEMM_RULE_VERIFIER_SPEC_TRANSLATOR_H

#include "GemmOpt/RewriteRuleSpec.h"

#include <z3++.h>

#include <string>
#include <utility>
#include <vector>

namespace rule_verifier {

class Translator {
public:
  /// `context` must round to nearest even (the element + of fp32).
  Translator(z3::context &context, unsigned width, gemm_rules::Element element, unsigned bound)
      : context(context), width(width), element(element), bound(bound) {}

  z3::expr operator()(const gemm_rules::ExprRef &expression);
  z3::sort sort(gemm_rules::Sort sort);

  z3::context &context;
  const unsigned width;
  const gemm_rules::Element element;
  const unsigned bound;

private:
  struct Binding {
    std::string name;
    z3::expr term;
    int unrolled; // The number a Variable of AllOf, AnyOf or Fold stands for; -1 otherwise.
  };
  const Binding &lookup(const std::string &name) const;
  std::vector<Binding> scope;
};

} // namespace rule_verifier

#endif
