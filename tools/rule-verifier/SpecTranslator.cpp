// See SpecTranslator.h.
#include "SpecTranslator.h"

#include <cstdint>
#include <stdexcept>

using namespace rule_verifier;
using gemm_rules::Element;
using gemm_rules::ExprRef;
using gemm_rules::Op;
using gemm_rules::Sort;

z3::sort Translator::sort(Sort s) {
  switch (s) {
  case Sort::Bool:
    return context.bool_sort();
  case Sort::Index:
    return context.bv_sort(width);
  case Sort::Element:
    return element == Element::Float32 ? context.fpa_sort(8, 24) : context.bv_sort(32);
  case Sort::Integer:
    return context.int_sort();
  case Sort::IndexToIndex:
    return context.array_sort(sort(Sort::Index), sort(Sort::Index));
  case Sort::IndexToBool:
    return context.array_sort(sort(Sort::Index), sort(Sort::Bool));
  case Sort::IndexToElement:
    return context.array_sort(sort(Sort::Index), sort(Sort::Element));
  }
  throw std::logic_error("rule table: unknown sort");
}

const Translator::Binding &Translator::lookup(const std::string &name) const {
  for (auto it = scope.rbegin(); it != scope.rend(); ++it)
    if (it->name == name)
      return *it;
  throw std::logic_error("rule table: variable '" + name + "' is not bound");
}

z3::expr Translator::operator()(const ExprRef &e) {
  if (!e)
    throw std::logic_error("rule table: a null expression");
  Translator &self = *this;
  const bool floating = element == Element::Float32;
  auto arg = [&](size_t n) { return self(e->args.at(n)); };
  auto finite = [&](const z3::expr &value) {
    return floating && value.is_fpa() ? !value.mk_is_nan() && !value.mk_is_inf() : context.bool_val(true);
  };
  // The least signed value of the width, as int64_t (at 64 bits, INT64_MIN itself).
  const int64_t least = width >= 64 ? INT64_MIN : -(int64_t(1) << (width - 1));

  switch (e->op) {
  case Op::Constant:
    return context.constant(e->name.c_str(), sort(e->sort));
  case Op::Variable:
    return lookup(e->name).term;
  case Op::Member: {
    const Binding &binding = lookup(e->args.at(0)->name);
    if (binding.unrolled < 0)
      throw std::logic_error("rule table: a member of '" + e->name + "' at a variable that is not unrolled");
    return context.constant((e->name + std::to_string(binding.unrolled)).c_str(), sort(e->sort));
  }
  case Op::Literal:
    if (e->sort == Sort::Integer)
      return context.int_val(e->value);
    if (e->sort == Sort::Element)
      return floating ? context.fpa_val(static_cast<float>(e->value)) : context.bv_val(e->value, 32);
    return context.bv_val(e->value, width);
  case Op::True:
    return context.bool_val(true);
  case Op::False:
    return context.bool_val(false);
  case Op::LeastSigned:
    return context.bv_val(uint64_t(1) << (width - 1), width);
  case Op::SearchBound:
    return context.bv_val(bound, width);
  case Op::IntegerLeast:
    return context.int_val(least);
  case Op::IntegerGreatest:
    return context.int_val(-(least + 1));

  case Op::Not:
    return !arg(0);
  case Op::And:
  case Op::Or: {
    // A chain of binary connectives, the first operand innermost: the shape the rules had
    // when they were written against Z3's C++ API, and the one their timings were measured
    // with (an n-ary conjunction is the same formula and, measured, a slower query).
    if (e->args.empty())
      return context.bool_val(e->op == Op::And);
    z3::expr chain = arg(0);
    for (size_t n = 1; n < e->args.size(); ++n)
      chain = e->op == Op::And ? chain && arg(n) : chain || arg(n);
    return chain;
  }
  case Op::Implies:
    return z3::implies(arg(0), arg(1));
  case Op::Ite: {
    // A condition over unrolled variables alone is a constant: then one branch is the term.
    z3::expr condition = arg(0).simplify();
    if (condition.is_true())
      return arg(1);
    if (condition.is_false())
      return arg(2);
    return z3::ite(condition, arg(1), arg(2));
  }
  case Op::Equal:
    return arg(0) == arg(1);
  case Op::Distinct:
    return arg(0) != arg(1);

  case Op::Add:
    return arg(0) + arg(1); // Of floats: fp.add in the context's rounding mode.
  case Op::Subtract:
    return arg(0) - arg(1);
  case Op::Multiply:
    return arg(0) * arg(1);
  case Op::Negate:
    return -arg(0);
  case Op::Remainder:
    return z3::srem(arg(0), arg(1));
  case Op::Quotient:
    return arg(0) / arg(1); // Of bit-vectors: bvsdiv.

  case Op::SignedLess:
    return arg(0) < arg(1); // Of bit-vectors: bvslt.
  case Op::SignedLessEqual:
    return arg(0) <= arg(1);
  case Op::SignedGreater:
    return arg(0) > arg(1);
  case Op::SignedGreaterEqual:
    return arg(0) >= arg(1);
  case Op::UnsignedLess:
    return z3::ult(arg(0), arg(1));
  case Op::UnsignedLessEqual:
    return z3::ule(arg(0), arg(1));
  case Op::AddFits: {
    z3::expr a = arg(0), b = arg(1);
    return z3::bvadd_no_overflow(a, b, true) && z3::bvadd_no_underflow(a, b);
  }
  case Op::SubtractFits: {
    z3::expr a = arg(0), b = arg(1);
    return z3::bvsub_no_overflow(a, b) && z3::bvsub_no_underflow(a, b, true);
  }
  case Op::MultiplyFits: {
    z3::expr a = arg(0), b = arg(1);
    return z3::bvmul_no_overflow(a, b, true) && z3::bvmul_no_underflow(a, b);
  }

  case Op::Differs: {
    z3::expr a = arg(0), b = arg(1);
    return floating ? finite(a) && finite(b) && !z3::fp_eq(a, b) : a != b;
  }
  case Op::Finite:
    return finite(arg(0));

  case Op::Select:
    return z3::select(arg(0), arg(1));
  case Op::Store:
    return z3::store(arg(0), arg(1), arg(2));
  case Op::ConstantArray:
    return z3::const_array(sort(Sort::Index), arg(0));
  case Op::Apply: {
    z3::sort_vector domain(context);
    z3::expr_vector arguments(context);
    for (const ExprRef &argument : e->args) {
      domain.push_back(sort(argument->sort));
      arguments.push_back(self(argument));
    }
    return context.function(e->name.c_str(), domain, sort(e->sort))(arguments);
  }

  case Op::ForAll: {
    z3::expr_vector variables(context);
    const size_t count = e->args.size() - 1;
    for (size_t n = 0; n < count; ++n) {
      const ExprRef &variable = e->args[n];
      z3::expr term = context.constant(variable->name.c_str(), sort(variable->sort));
      variables.push_back(term);
      scope.push_back({variable->name, term, -1});
    }
    z3::expr body = self(e->args.back());
    for (size_t n = 0; n < count; ++n)
      scope.pop_back();
    return z3::forall(variables, body);
  }
  case Op::AllOf:
  case Op::AnyOf: {
    z3::expr_vector parts(context);
    const unsigned count = e->count.resolve(bound);
    for (unsigned n = 0; n < count; ++n) {
      scope.push_back({e->args[0]->name, context.bv_val(n, width), int(n)});
      parts.push_back(self(e->args[1]));
      scope.pop_back();
    }
    return e->op == Op::AllOf ? z3::mk_and(parts) : z3::mk_or(parts);
  }
  case Op::Fold: {
    z3::expr accumulator = arg(2);
    const unsigned count = e->count.resolve(bound);
    for (unsigned n = 0; n < count; ++n) {
      scope.push_back({e->args[0]->name, context.bv_val(n, width), int(n)});
      scope.push_back({e->args[1]->name, accumulator, -1});
      z3::expr next = self(e->args[3]);
      scope.pop_back();
      scope.pop_back();
      accumulator = next;
    }
    return accumulator;
  }
  }
  throw std::logic_error("rule table: unknown operator");
}
