/* check_nest_records.c: the independent check of the in-bounds claim of gemm-opt's nest
 * records, in C.
 *
 *     cc -std=c11 -O2 -Wall -Wextra -o check_nest_records check_nest_records.c
 *
 *     check_nest_records RECORDS.json --mlir INPUT.mlir [--certificate VerifiedRules.inc]
 *     check_nest_records RECORDS.json --record-only
 *     check_nest_records --self-test
 *
 * This is check_nest_records.py again, check for check and message for message: the same
 * claim, the same sufficient conditions (integer_check), the same replay of the claim's
 * definition at a small width (brute_check), the same reader of the input (read_nest), the
 * same comparison with the build's certificate, in the same order. What that script's head
 * says of the claim and of what is NOT checked holds here word for word, and is not repeated.
 * It shares no code with gemm-opt and none with the script; it links the C library only, is
 * built by nothing of this repository's build, and is called by nothing of gemm-opt.
 *
 * Where C is not Python, and what is done about it:
 *
 *   integers   Python's have no limit. Here a number of the claim is a signed 128-bit value
 *              (__int128, GCC and Clang), and every addition, subtraction and multiplication
 *              of the decision goes through ck_add, ck_sub and ck_mul, which reject the claim
 *              when the result does not fit: nothing wraps, and a claim whose arithmetic
 *              leaves 128 bits is REJECTED, not decided. An integer of the record is read when
 *              it is in [-2^63, 2^64 - 1], what a 64-bit writer can print; one beyond is
 *              rejected where the claim needs it. The enumeration's arithmetic is modular,
 *              at 8 bits or fewer, and reduces every operand first.
 *   JSON       A parser of its own (json_parse): the grammar of RFC 8259, with NaN, Infinity
 *              and -Infinity as Python reads them, the last of two equal keys as Python keeps
 *              it, and a limit on nesting. No number is read through a double.
 *   text       No regular-expression library. Each pattern of the script is matched by hand,
 *              to the same language: the script's patterns are deterministic where they are
 *              used, and the two places where its greedy `.*` decides (the subscripts of an
 *              access, the parts of a guard's text) are written out as the script's engine
 *              resolves them. Letters, digits and spaces are ASCII's here; the script's are
 *              Unicode's.
 *   crashes    Four records make the script stop with a Python exception (a traceback, exit
 *              status 1, no verdict). Here each is a REJECTED of its own: a claim not made
 *              that names the tier SYMBOLIC and has no list of conjuncts; an obligation whose
 *              `answer` is no string; a function with no `{` after its arguments; a view of
 *              rank 0 compared with the input.
 *   messages   Identical to the script's for every record whose values are integers,
 *              strings, booleans and null where the script prints them. A value of another
 *              kind that the script prints with %s (a list where a number is expected) is
 *              printed here as Python would print it, except a floating-point number, which is
 *              printed with 17 digits. A file that cannot be read is named with the C
 *              library's reason, not Python's.
 *
 * Exit status: 0 when no claim is rejected, 1 when one is, 2 for a file that cannot be read.
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef __int128 i128;
typedef unsigned __int128 u128;

#define BRUTE_LIMIT ((i128)2000000)

/* ------------------------------------------------------------------------------------ */
/* Memory, text, and the rejection of a claim.                                          */
/* ------------------------------------------------------------------------------------ */

/* Nothing is freed: the process checks one file and ends. Built with the address sanitizer
 * (the tests are), that is not to be reported as a leak. */
#if defined(__SANITIZE_ADDRESS__)
const char *__asan_default_options(void);
const char *__asan_default_options(void) { return "detect_leaks=0"; }
#endif

static void *xmalloc(size_t size) {
  void *p = malloc(size ? size : 1);
  if (!p) {
    fputs("check_nest_records: out of memory\n", stderr);
    exit(2);
  }
  return p;
}

static void *xgrow(void *p, size_t size) {
  p = realloc(p, size ? size : 1);
  if (!p) {
    fputs("check_nest_records: out of memory\n", stderr);
    exit(2);
  }
  return p;
}

static char *vfmt(const char *format, va_list args) {
  va_list copy;
  va_copy(copy, args);
  int length = vsnprintf(NULL, 0, format, copy);
  va_end(copy);
  if (length < 0) {
    fputs("check_nest_records: a message cannot be formatted\n", stderr);
    exit(2);
  }
  char *out = xmalloc((size_t)length + 1);
  vsnprintf(out, (size_t)length + 1, format, args);
  return out;
}

static char *fmt(const char *format, ...) {
  va_list args;
  va_start(args, format);
  char *out = vfmt(format, args);
  va_end(args);
  return out;
}

static char *substr(const char *begin, size_t length) {
  char *out = xmalloc(length + 1);
  memcpy(out, begin, length);
  out[length] = 0;
  return out;
}

/* A 128-bit value in decimal. */
static const char *i128s(i128 value) {
  char digits[48];
  int at = 47;
  digits[at] = 0;
  u128 magnitude = value < 0 ? (u128)0 - (u128)value : (u128)value;
  do {
    digits[--at] = (char)('0' + (int)(magnitude % 10));
    magnitude /= 10;
  } while (magnitude);
  if (value < 0)
    digits[--at] = '-';
  return substr(digits + at, (size_t)(47 - at));
}

/* The script's `raise Reject(...)`: the claim is not confirmed, or the record cannot be read
 * as one. Control goes to the innermost try_ function below. */
static jmp_buf *handler;
static char *reject_text;

static void reject(const char *format, ...) {
  va_list args;
  va_start(args, format);
  reject_text = vfmt(format, args);
  va_end(args);
  if (!handler) {
    fprintf(stderr, "check_nest_records: %s\n", reject_text);
    exit(2);
  }
  longjmp(*handler, 1);
}

/* The arithmetic of the decision: exact, or the claim is rejected. */
static const char *const kTooWide =
    "the arithmetic of the claim does not fit 128 bits: nothing of it is decided here";

static i128 ck_add(i128 a, i128 b) {
  i128 r;
  if (__builtin_add_overflow(a, b, &r))
    reject("%s", kTooWide);
  return r;
}
static i128 ck_sub(i128 a, i128 b) {
  i128 r;
  if (__builtin_sub_overflow(a, b, &r))
    reject("%s", kTooWide);
  return r;
}
static i128 ck_mul(i128 a, i128 b) {
  i128 r;
  if (__builtin_mul_overflow(a, b, &r))
    reject("%s", kTooWide);
  return r;
}
/* 2^n, for n up to 64. */
static i128 pow2(int n) { return (i128)1 << n; }

/* A growing text. */
typedef struct {
  char *text;
  size_t length, capacity;
} Text;

static void text_put(Text *t, const char *s) {
  size_t n = strlen(s);
  if (t->length + n + 1 > t->capacity) {
    t->capacity = (t->length + n + 1) * 2;
    t->text = xgrow(t->text, t->capacity);
  }
  memcpy(t->text + t->length, s, n + 1);
  t->length += n;
}
static const char *text_of(Text *t) { return t->text ? t->text : ""; }

static int is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
static int is_digit(char c) { return c >= '0' && c <= '9'; }
static int is_word(char c) { return is_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
/* A character of an SSA name: [\w.$-]. */
static int is_name(char c) { return is_word(c) || c == '.' || c == '$' || c == '-'; }

/* Python's str.strip(). */
static char *strip(const char *begin, size_t length) {
  while (length && is_space(*begin)) {
    ++begin;
    --length;
  }
  while (length && is_space(begin[length - 1]))
    --length;
  return substr(begin, length);
}

/* Python's str.replace(" ", ""). */
static char *without_spaces(const char *s) {
  char *out = xmalloc(strlen(s) + 1);
  size_t n = 0;
  for (; *s; ++s)
    if (*s != ' ')
      out[n++] = *s;
  out[n] = 0;
  return out;
}

/* Digits as a value; 0 when they do not fit 128 bits. */
static int digits_value(const char *begin, size_t length, i128 *out) {
  i128 value = 0;
  for (size_t n = 0; n < length; ++n)
    if (__builtin_mul_overflow(value, (i128)10, &value) || __builtin_add_overflow(value, (i128)(begin[n] - '0'), &value))
      return 0;
  *out = value;
  return 1;
}

/* ------------------------------------------------------------------------------------ */
/* JSON.                                                                                */
/* ------------------------------------------------------------------------------------ */

typedef enum { J_NULL, J_BOOL, J_INT, J_FLOAT, J_STR, J_ARR, J_OBJ } JKind;

typedef struct J {
  JKind kind;
  int boolean;
  int beyond;      /* J_INT: outside [-2^63, 2^64 - 1]; `integer` is then not its value. */
  i128 integer;
  char *text;      /* J_STR: the string. J_FLOAT and J_INT: the number as written. */
  size_t count;    /* J_ARR and J_OBJ. */
  struct J **items;
  char **keys;     /* J_OBJ. */
} J;

typedef struct {
  const char *at, *end;
  const char *error;
  int depth;
} JsonReader;

static void json_space(JsonReader *r) {
  while (r->at < r->end && (*r->at == ' ' || *r->at == '\t' || *r->at == '\n' || *r->at == '\r'))
    ++r->at;
}

static J *json_new(JKind kind) {
  J *value = xmalloc(sizeof *value);
  memset(value, 0, sizeof *value);
  value->kind = kind;
  return value;
}

static int json_hex4(JsonReader *r, unsigned *out) {
  if (r->end - r->at < 4)
    return 0;
  unsigned value = 0;
  for (int n = 0; n < 4; ++n) {
    char c = r->at[n];
    int digit = is_digit(c) ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
    if (digit < 0)
      return 0;
    value = value * 16 + (unsigned)digit;
  }
  r->at += 4;
  *out = value;
  return 1;
}

static char *json_string(JsonReader *r) {
  /* At the opening quote. */
  ++r->at;
  Text out = {0};
  text_put(&out, "");
  while (1) {
    if (r->at >= r->end) {
      r->error = "a string does not end";
      return NULL;
    }
    unsigned char c = (unsigned char)*r->at++;
    if (c == '"')
      return out.text;
    if (c < 0x20) {
      r->error = "a control character in a string";
      return NULL;
    }
    char piece[5] = {0};
    if (c != '\\') {
      piece[0] = (char)c;
      text_put(&out, piece);
      continue;
    }
    if (r->at >= r->end) {
      r->error = "a string does not end";
      return NULL;
    }
    char escape = *r->at++;
    unsigned code = 0;
    switch (escape) {
    case '"': code = '"'; break;
    case '\\': code = '\\'; break;
    case '/': code = '/'; break;
    case 'b': code = '\b'; break;
    case 'f': code = '\f'; break;
    case 'n': code = '\n'; break;
    case 'r': code = '\r'; break;
    case 't': code = '\t'; break;
    case 'u': {
      if (!json_hex4(r, &code)) {
        r->error = "an ill-formed \\u escape";
        return NULL;
      }
      /* A surrogate pair is one character. */
      if (code >= 0xD800 && code <= 0xDBFF && r->end - r->at >= 6 && r->at[0] == '\\' && r->at[1] == 'u') {
        JsonReader ahead = *r;
        ahead.at += 2;
        unsigned low = 0;
        if (json_hex4(&ahead, &low) && low >= 0xDC00 && low <= 0xDFFF) {
          code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
          r->at = ahead.at;
        }
      }
      break;
    }
    default:
      r->error = "an ill-formed escape in a string";
      return NULL;
    }
    /* UTF-8. A character 0 would end a C string: it is written as the two bytes C0 80. */
    if (code == 0) {
      piece[0] = (char)0xC0;
      piece[1] = (char)0x80;
    } else if (code < 0x80) {
      piece[0] = (char)code;
    } else if (code < 0x800) {
      piece[0] = (char)(0xC0 | (code >> 6));
      piece[1] = (char)(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
      piece[0] = (char)(0xE0 | (code >> 12));
      piece[1] = (char)(0x80 | ((code >> 6) & 0x3F));
      piece[2] = (char)(0x80 | (code & 0x3F));
    } else {
      piece[0] = (char)(0xF0 | (code >> 18));
      piece[1] = (char)(0x80 | ((code >> 12) & 0x3F));
      piece[2] = (char)(0x80 | ((code >> 6) & 0x3F));
      piece[3] = (char)(0x80 | (code & 0x3F));
    }
    text_put(&out, piece);
  }
}

static int json_word(JsonReader *r, const char *word) {
  size_t n = strlen(word);
  if ((size_t)(r->end - r->at) >= n && memcmp(r->at, word, n) == 0) {
    r->at += n;
    return 1;
  }
  return 0;
}

static J *json_value(JsonReader *r) {
  json_space(r);
  if (r->at >= r->end) {
    r->error = "a value is expected at the end";
    return NULL;
  }
  if (++r->depth > 512) {
    r->error = "values are nested more than 512 deep";
    return NULL;
  }
  J *value = NULL;
  char c = *r->at;
  if (c == '{' || c == '[') {
    const char close = c == '{' ? '}' : ']';
    value = json_new(c == '{' ? J_OBJ : J_ARR);
    ++r->at;
    json_space(r);
    if (r->at < r->end && *r->at == close) {
      ++r->at;
    } else {
      size_t capacity = 0;
      while (1) {
        char *key = NULL;
        if (value->kind == J_OBJ) {
          json_space(r);
          if (r->at >= r->end || *r->at != '"') {
            r->error = "a key of an object is expected";
            return NULL;
          }
          key = json_string(r);
          if (!key)
            return NULL;
          json_space(r);
          if (r->at >= r->end || *r->at != ':') {
            r->error = "a `:` is expected after a key";
            return NULL;
          }
          ++r->at;
        }
        J *item = json_value(r);
        if (!item)
          return NULL;
        if (value->count == capacity) {
          capacity = capacity ? capacity * 2 : 8;
          value->items = xgrow(value->items, capacity * sizeof *value->items);
          if (value->kind == J_OBJ)
            value->keys = xgrow(value->keys, capacity * sizeof *value->keys);
        }
        value->items[value->count] = item;
        if (value->kind == J_OBJ)
          value->keys[value->count] = key;
        ++value->count;
        json_space(r);
        if (r->at < r->end && *r->at == ',') {
          ++r->at;
          continue;
        }
        if (r->at < r->end && *r->at == close) {
          ++r->at;
          break;
        }
        r->error = "a `,` or the end of an array or object is expected";
        return NULL;
      }
    }
  } else if (c == '"') {
    char *text = json_string(r);
    if (!text)
      return NULL;
    value = json_new(J_STR);
    value->text = text;
  } else if (json_word(r, "true") || json_word(r, "false")) {
    value = json_new(J_BOOL);
    value->boolean = r->at[-1] == 'e' && r->at[-2] == 'u';
  } else if (json_word(r, "null")) {
    value = json_new(J_NULL);
  } else if (json_word(r, "NaN") || json_word(r, "Infinity") || json_word(r, "-Infinity")) {
    value = json_new(J_FLOAT);
    value->text = substr(c == 'N' ? "nan" : c == 'I' ? "inf" : "-inf", c == '-' ? 4 : 3);
  } else if (c == '-' || is_digit(c)) {
    const char *begin = r->at;
    if (*r->at == '-')
      ++r->at;
    const char *digits = r->at;
    while (r->at < r->end && is_digit(*r->at))
      ++r->at;
    size_t count = (size_t)(r->at - digits);
    if (count == 0 || (count > 1 && *digits == '0')) {
      r->error = "an ill-formed number";
      return NULL;
    }
    int integer = 1;
    if (r->at < r->end && *r->at == '.') {
      integer = 0;
      const char *fraction = ++r->at;
      while (r->at < r->end && is_digit(*r->at))
        ++r->at;
      if (r->at == fraction) {
        r->error = "an ill-formed number";
        return NULL;
      }
    }
    if (r->at < r->end && (*r->at == 'e' || *r->at == 'E')) {
      integer = 0;
      ++r->at;
      if (r->at < r->end && (*r->at == '+' || *r->at == '-'))
        ++r->at;
      const char *exponent = r->at;
      while (r->at < r->end && is_digit(*r->at))
        ++r->at;
      if (r->at == exponent) {
        r->error = "an ill-formed number";
        return NULL;
      }
    }
    value = json_new(integer ? J_INT : J_FLOAT);
    value->text = substr(begin, (size_t)(r->at - begin));
    if (integer) {
      i128 magnitude = 0;
      /* What a 64-bit writer prints: -2^63 .. 2^64 - 1. */
      if (!digits_value(digits, count, &magnitude) || magnitude > (*begin == '-' ? pow2(63) : pow2(64) - 1))
        value->beyond = 1;
      else
        value->integer = *begin == '-' ? -magnitude : magnitude;
    }
  } else {
    r->error = "a value is expected";
    return NULL;
  }
  --r->depth;
  return value;
}

static J *json_parse(const char *text, size_t length, const char **error) {
  JsonReader reader = {text, text + length, NULL, 0};
  J *value = json_value(&reader);
  if (value) {
    json_space(&reader);
    if (reader.at != reader.end) {
      reader.error = "text after the value";
      value = NULL;
    }
  }
  *error = reader.error;
  return value;
}

/* The member of an object, the last of that key as Python keeps it; NULL when `object` is no
 * object or has none. */
static J *member(const J *object, const char *key) {
  if (!object || object->kind != J_OBJ)
    return NULL;
  for (size_t n = object->count; n-- > 0;)
    if (strcmp(object->keys[n], key) == 0)
      return object->items[n];
  return NULL;
}

/* Python's repr of a string. */
static void repr_string(Text *out, const char *s) {
  const char quote = strchr(s, '\'') && !strchr(s, '"') ? '"' : '\'';
  char piece[8];
  snprintf(piece, sizeof piece, "%c", quote);
  text_put(out, piece);
  for (; *s; ++s) {
    unsigned char c = (unsigned char)*s;
    if (c == '\\' || c == (unsigned char)quote)
      snprintf(piece, sizeof piece, "\\%c", c);
    else if (c == '\n')
      snprintf(piece, sizeof piece, "\\n");
    else if (c == '\r')
      snprintf(piece, sizeof piece, "\\r");
    else if (c == '\t')
      snprintf(piece, sizeof piece, "\\t");
    else if (c < 0x20 || c == 0x7F)
      snprintf(piece, sizeof piece, "\\x%02x", c);
    else
      snprintf(piece, sizeof piece, "%c", c);
    text_put(out, piece);
  }
  snprintf(piece, sizeof piece, "%c", quote);
  text_put(out, piece);
}

/* A value as Python's %s prints it (`top`), or as its repr inside a list or a dict. */
static void python_text(Text *out, const J *value, int top) {
  if (!value || value->kind == J_NULL) {
    text_put(out, "None");
  } else if (value->kind == J_BOOL) {
    text_put(out, value->boolean ? "True" : "False");
  } else if (value->kind == J_INT) {
    text_put(out, value->text);
  } else if (value->kind == J_FLOAT) {
    char *end = NULL;
    double number = strtod(value->text, &end);
    char printed[64];
    snprintf(printed, sizeof printed, "%.17g", number);
    text_put(out, printed);
    if (!strpbrk(printed, ".enN"))
      text_put(out, ".0");
  } else if (value->kind == J_STR) {
    if (top)
      text_put(out, value->text);
    else
      repr_string(out, value->text);
  } else {
    text_put(out, value->kind == J_ARR ? "[" : "{");
    if (value->kind == J_ARR) {
      for (size_t n = 0; n < value->count; ++n) {
        if (n)
          text_put(out, ", ");
        python_text(out, value->items[n], 0);
      }
    } else {
      /* A dict has each key once, at the place of its first occurrence, with its last value. */
      int first = 1;
      for (size_t n = 0; n < value->count; ++n) {
        int earlier = 0;
        for (size_t m = 0; m < n; ++m)
          earlier = earlier || strcmp(value->keys[m], value->keys[n]) == 0;
        if (earlier)
          continue;
        if (!first)
          text_put(out, ", ");
        first = 0;
        repr_string(out, value->keys[n]);
        text_put(out, ": ");
        python_text(out, member(value, value->keys[n]), 0);
      }
    }
    text_put(out, value->kind == J_ARR ? "]" : "}");
  }
}

static const char *pystr(const J *value) {
  Text out = {0};
  python_text(&out, value, 1);
  return text_of(&out);
}

/* Python's len() of a list, a dict or a string. */
static size_t python_length(const J *value) {
  size_t length = 0;
  if (value->kind == J_ARR)
    return value->count;
  if (value->kind == J_OBJ) {
    /* Each key once. */
    for (size_t n = 0; n < value->count; ++n) {
      int earlier = 0;
      for (size_t m = 0; m < n; ++m)
        earlier = earlier || strcmp(value->keys[m], value->keys[n]) == 0;
      length += !earlier;
    }
    return length;
  }
  /* The characters of a string: the bytes of its UTF-8 that begin one. */
  for (const char *at = value->text; *at; ++at)
    length += ((unsigned char)*at & 0xC0) != 0x80;
  return length;
}

/* The script's get(): a member of `object` of the kind asked for, or the claim is rejected. */
static J *get(const J *object, const char *key, JKind kind, const char *where) {
  J *value = member(object, key);
  if (!value)
    reject("the record has no `%s.%s`", where, key);
  if (value->kind != kind)
    reject("`%s.%s` of the record is no %s", where, key,
           kind == J_OBJ ? "dict" : kind == J_ARR ? "list" : kind == J_STR ? "str" : kind == J_INT ? "int" : "bool");
  if (kind == J_INT && value->beyond)
    reject("`%s.%s` of the record, %s, is an integer beyond 64 bits, which this checker does not read", where, key,
           value->text);
  return value;
}
static i128 get_int(const J *object, const char *key, const char *where) {
  return get(object, key, J_INT, where)->integer;
}
static int get_bool(const J *object, const char *key, const char *where) {
  return get(object, key, J_BOOL, where)->boolean;
}
static const char *get_str(const J *object, const char *key, const char *where) {
  return get(object, key, J_STR, where)->text;
}

/* Python's `value == n` for a value of a record: a number that is n, or the boolean of it. */
static int equals_int(const J *value, i128 n) {
  if (!value)
    return 0;
  if (value->kind == J_INT)
    return !value->beyond && value->integer == n;
  if (value->kind == J_BOOL)
    return value->boolean == n;
  if (value->kind == J_FLOAT) {
    char *end = NULL;
    return strtod(value->text, &end) == (double)n;
  }
  return 0;
}

/* ------------------------------------------------------------------------------------ */
/* Affine forms over symbols.                                                           */
/* ------------------------------------------------------------------------------------ */

/* An argument of the function (`a` its number), or an extent of a root (`a` the root, `b`
 * the dimension). */
typedef struct {
  int extent;
  i128 a, b;
} Sym;

static int sym_same(Sym x, Sym y) { return x.extent == y.extent && x.a == y.a && x.b == y.b; }
/* The order of the script's tuples: ("arg", n) before ("ext", root, dimension). */
static int sym_before(Sym x, Sym y) {
  if (x.extent != y.extent)
    return x.extent < y.extent;
  if (x.a != y.a)
    return x.a < y.a;
  return x.b < y.b;
}
static Sym sym_arg(i128 n) { return (Sym){0, n, 0}; }
static Sym sym_ext(i128 root, i128 dimension) { return (Sym){1, root, dimension}; }

static const char *sym_text(Sym s) {
  if (!s.extent)
    return fmt("argument %s", i128s(s.a));
  return fmt("extent %s of root %s", i128s(s.b), i128s(s.a));
}

/* constant + the sum of coefficient * symbol; no coefficient is 0, and the terms keep the
 * order in which they came (the order of a Python dict). */
typedef struct {
  i128 constant;
  int count;
  Sym *symbols;
  i128 *coefficients;
} Form;

static Form form_constant(i128 constant) { return (Form){constant, 0, NULL, NULL}; }

/* a + sign * b. */
static Form form_plus(Form a, Form b, int sign) {
  Form out = {ck_add(a.constant, ck_mul(sign, b.constant)), 0, NULL, NULL};
  out.symbols = xmalloc((size_t)(a.count + b.count) * sizeof *out.symbols);
  out.coefficients = xmalloc((size_t)(a.count + b.count) * sizeof *out.coefficients);
  for (int n = 0; n < a.count; ++n) {
    out.symbols[out.count] = a.symbols[n];
    out.coefficients[out.count++] = a.coefficients[n];
  }
  for (int n = 0; n < b.count; ++n) {
    int at = 0;
    while (at < out.count && !sym_same(out.symbols[at], b.symbols[n]))
      ++at;
    if (at == out.count) {
      out.symbols[out.count] = b.symbols[n];
      out.coefficients[out.count++] = 0;
    }
    out.coefficients[at] = ck_add(out.coefficients[at], ck_mul(sign, b.coefficients[n]));
  }
  int kept = 0;
  for (int n = 0; n < out.count; ++n)
    if (out.coefficients[n] != 0) {
      out.symbols[kept] = out.symbols[n];
      out.coefficients[kept++] = out.coefficients[n];
    }
  out.count = kept;
  return out;
}

static Form form_term(Sym symbol, i128 coefficient) {
  Form one = {0, 1, xmalloc(sizeof(Sym)), xmalloc(sizeof(i128))};
  one.symbols[0] = symbol;
  one.coefficients[0] = coefficient;
  return form_plus(form_constant(0), one, 1);
}

/* The same terms, in any order. */
static int form_same_terms(Form a, Form b) {
  if (a.count != b.count)
    return 0;
  for (int n = 0; n < a.count; ++n) {
    int found = 0;
    for (int m = 0; m < b.count; ++m)
      found = found || (sym_same(a.symbols[n], b.symbols[m]) && a.coefficients[n] == b.coefficients[m]);
    if (!found)
      return 0;
  }
  return 1;
}

static const char *form_text(Form f) {
  /* The terms in the order of their symbols. */
  int *order = xmalloc((size_t)f.count * sizeof *order);
  for (int n = 0; n < f.count; ++n) {
    int at = n;
    while (at > 0 && sym_before(f.symbols[n], f.symbols[order[at - 1]])) {
      order[at] = order[at - 1];
      --at;
    }
    order[at] = n;
  }
  Text out = {0};
  for (int n = 0; n < f.count; ++n) {
    if (n)
      text_put(&out, " + ");
    if (f.coefficients[order[n]] != 1)
      text_put(&out, fmt("%s * ", i128s(f.coefficients[order[n]])));
    text_put(&out, sym_text(f.symbols[order[n]]));
  }
  if (f.constant != 0 || f.count == 0) {
    if (f.count)
      text_put(&out, " + ");
    text_put(&out, i128s(f.constant));
  }
  return text_of(&out);
}

/* ------------------------------------------------------------------------------------ */
/* The claim, as data.                                                                  */
/* ------------------------------------------------------------------------------------ */

/* constant + the sum of coefficient * level: a subscript. No coefficient is 0, no level is
 * there twice, and the terms keep the order in which they came. */
typedef struct {
  i128 constant;
  int count;
  i128 *levels, *coefficients;
} Subscript;

static void subscript_add(Subscript *s, i128 level, i128 coefficient) {
  for (int n = 0; n < s->count; ++n)
    if (s->levels[n] == level) {
      s->coefficients[n] = ck_add(s->coefficients[n], coefficient);
      return;
    }
  s->levels = xgrow(s->levels, (size_t)(s->count + 1) * sizeof *s->levels);
  s->coefficients = xgrow(s->coefficients, (size_t)(s->count + 1) * sizeof *s->coefficients);
  s->levels[s->count] = level;
  s->coefficients[s->count++] = coefficient;
}
static void subscript_drop_zeros(Subscript *s) {
  int kept = 0;
  for (int n = 0; n < s->count; ++n)
    if (s->coefficients[n] != 0) {
      s->levels[kept] = s->levels[n];
      s->coefficients[kept++] = s->coefficients[n];
    }
  s->count = kept;
}
static int subscript_same(const Subscript *a, const Subscript *b) {
  if (a->constant != b->constant || a->count != b->count)
    return 0;
  for (int n = 0; n < a->count; ++n) {
    int found = 0;
    for (int m = 0; m < b->count; ++m)
      found = found || (a->levels[n] == b->levels[m] && a->coefficients[n] == b->coefficients[m]);
    if (!found)
      return 0;
  }
  return 1;
}

typedef struct {
  char view;
  i128 root;
  int dimension;
  Subscript subscript;
} Dim;

static const char *dim_where(const Dim *d) { return fmt("dimension %d of the view of %c", d->dimension, d->view); }

typedef struct {
  int symbolic; /* 0: the constant `value`. 1: the parameter `symbol`. */
  i128 value;
  Sym symbol;
} Upper;

typedef struct {
  i128 root, dimension;
  Form form;
} Guard;

typedef struct {
  int width;
  int levels;
  Upper *uppers;
  /* The extents of the function's roots, in the order of the roots and their dimensions:
   * `fixed_known` where the root's type fixes one. */
  int fixed_count;
  i128 *fixed_root;
  int *fixed_dimension, *fixed_known;
  i128 *fixed_value;
  int dim_count;
  Dim *dims;
  int guard_count;
  Guard *guards;
} Claim;

/* The place of extent `dimension` of `root` among the claim's extents, or -1. */
static int fixed_at(const Claim *c, i128 root, i128 dimension) {
  for (int n = 0; n < c->fixed_count; ++n)
    if (c->fixed_root[n] == root && c->fixed_dimension[n] == dimension)
      return n;
  return -1;
}
/* Whether a root's type fixes the extent a symbol names, and then at what. */
static int fixed_value_of(const Claim *c, Sym s, i128 *value) {
  int at = s.extent ? fixed_at(c, s.a, s.b) : -1;
  if (at < 0 || !c->fixed_known[at])
    return 0;
  *value = c->fixed_value[at];
  return 1;
}
static int is_parameter(const Claim *c, Sym s) {
  for (int l = 0; l < c->levels; ++l)
    if (c->uppers[l].symbolic && sym_same(c->uppers[l].symbol, s))
      return 1;
  return 0;
}

/* The script's Claim.ranges(): the box of the symbols at a width. A parameter a level runs to
 * is 1 .. 2^(w-1) - 1, an extent the type fixes is that value, any other symbol is any
 * unsigned value. The box is not built: range_of answers for one symbol, and check_ranges
 * makes the rejection the script makes while it builds it. */
static void check_ranges(const Claim *c, int w) {
  const i128 smax = pow2(w - 1) - 1;
  for (int n = 0; n < c->fixed_count; ++n) {
    if (!c->fixed_known[n])
      continue;
    Sym s = sym_ext(c->fixed_root[n], c->fixed_dimension[n]);
    if (is_parameter(c, s) && !(c->fixed_value[n] >= 1 && c->fixed_value[n] <= smax))
      reject("a level runs to %s, which its type fixes at %s: no value of the run", sym_text(s),
             i128s(c->fixed_value[n]));
  }
}
static void range_of(const Claim *c, int w, Sym s, i128 *low, i128 *high) {
  i128 fixed;
  if (fixed_value_of(c, s, &fixed)) {
    *low = *high = fixed;
  } else if (is_parameter(c, s)) {
    *low = 1;
    *high = pow2(w - 1) - 1;
  } else {
    *low = 0;
    *high = pow2(w) - 1;
  }
}

/* The least (or the greatest) value of a form over the box, exactly. */
static i128 form_extreme(Form f, const Claim *c, int w, int least) {
  i128 value = f.constant;
  for (int n = 0; n < f.count; ++n) {
    i128 low, high;
    range_of(c, w, f.symbols[n], &low, &high);
    value = ck_add(value, ck_mul(f.coefficients[n], (f.coefficients[n] > 0) == (least != 0) ? low : high));
  }
  return value;
}

/* (L, H): the least subscript and the greatest plus one, as forms of the parameters. */
static void bounds_of(const Claim *c, const Dim *d, Form *low, Form *high) {
  *low = form_constant(d->subscript.constant);
#ifdef MUTANT_NO_PLUS_ONE
  *high = form_constant(d->subscript.constant);
#else
  *high = form_constant(ck_add(d->subscript.constant, 1));
#endif
  for (int n = 0; n < d->subscript.count; ++n) {
    const i128 level = d->subscript.levels[n], a = d->subscript.coefficients[n];
    if (!(level >= 0 && level < c->levels))
      reject("%s reads level %s, and the nest has %d", dim_where(d), i128s(level), c->levels);
    const Upper *upper = &c->uppers[level];
    /* a * (upper - 1) */
    Form span = upper->symbolic ? form_plus(form_constant(ck_sub(0, a)), form_term(upper->symbol, a), 1)
                                : form_constant(ck_mul(a, ck_sub(upper->value, 1)));
    if (a > 0)
      *high = form_plus(*high, span, 1);
    else
      *low = form_plus(*low, span, 1);
  }
}

/* The script's integer_check: rejects unless the subscript is shown inside its root at every
 * value. Returns how: "the root's type (...)" or "the conjunct >= ...". */
static const char *integer_check(const Claim *c, const Dim *d, int w, int use_guards) {
  const i128 smax = pow2(w - 1) - 1;
  for (int n = 0; n < d->subscript.count; ++n) {
    const i128 level = d->subscript.levels[n];
    if (level >= 0 && level < c->levels && !c->uppers[level].symbolic &&
        !(c->uppers[level].value >= 1 && c->uppers[level].value <= smax))
      reject("level %s runs to the constant %s, which is not in [1, %s]", i128s(level), i128s(c->uppers[level].value),
             i128s(smax));
  }
  check_ranges(c, w);
  Form low, high;
  bounds_of(c, d, &low, &high);
  const i128 least = form_extreme(low, c, w, 1);
#ifndef MUTANT_NO_LOWER_BOUND
  if (least < 0)
    reject("%s may be below 0: its least subscript, %s, is %s at some value of the run", dim_where(d), form_text(low),
           i128s(least));
#else
  (void)least;
#endif
  const int key = fixed_at(c, d->root, d->dimension);
  if (key < 0)
    reject("%s is of root %s, which has no such dimension", dim_where(d), i128s(d->root));
  const i128 most = form_extreme(high, c, w, 0);
  if (c->fixed_known[key] && most <= c->fixed_value[key])
    return fmt("the root's type (%s)", i128s(c->fixed_value[key]));
  Text tried = {0};
  for (int n = 0; use_guards && n < c->guard_count; ++n) {
    const Guard *guard = &c->guards[n];
    if (guard->root != d->root || guard->dimension != d->dimension)
      continue;
    /* The guard compares as unsigned values of w bits: it says what it reads only when its
     * right-hand side is such a value at every value of the run. */
#ifndef MUTANT_NO_WRAP_CHECK
    if (form_extreme(guard->form, c, w, 1) < 0 || form_extreme(guard->form, c, w, 0) > pow2(w) - 1) {
      text_put(&tried, fmt("; the conjunct >= %s may wrap at %d bits", form_text(guard->form), w));
      continue;
    }
#endif
    const i128 slack = form_extreme(form_plus(guard->form, high, -1), c, w, 1);
    if (slack >= 0)
      return fmt("the conjunct >= %s", form_text(guard->form));
    text_put(&tried, fmt("; the conjunct >= %s is short of the greatest subscript plus one, %s, by %s",
                         form_text(guard->form), form_text(high), i128s(ck_sub(0, slack))));
  }
  reject("%s is not kept below %s: its greatest subscript plus one is %s, as much as %s%s", dim_where(d),
         sym_text(sym_ext(d->root, d->dimension)), form_text(high), i128s(most),
         tried.length ? text_of(&tried)
                      : "; the root's type fixes no such extent and no conjunct of the guard is on it");
  return NULL;
}

/* integer_check, with its rejection caught: 1 and `how`, or 0 and reject_text. */
static int try_integer_check(const Claim *c, const Dim *d, int w, int use_guards, const char **how) {
  jmp_buf here;
  jmp_buf *outer = handler;
  handler = &here;
  if (setjmp(here) == 0) {
    const char *text = integer_check(c, d, w, use_guards);
    handler = outer;
    if (how)
      *how = text;
    return 1;
  }
  handler = outer;
  return 0;
}

/* x mod m, not negative. */
static i128 pmod(i128 x, i128 m) {
  x %= m;
  return x < 0 ? x + m : x;
}

/* The script's brute_check: the claim's definition for one subscript, run at every value of
 * `width` bits (8 or fewer). NULL when it holds, a counterexample as text when it does not,
 * and "skipped: ..." when the values are more than `limit` or a constant of the claim is no
 * value of the width. */
static const char *brute_check(const Claim *c, const Dim *d, int width, i128 limit) {
  const i128 mod = pow2(width), smax = pow2(width - 1) - 1;
  const Sym extent = sym_ext(d->root, d->dimension);
  /* The symbols the subscript depends on, and those of the guards on its extent. */
  int count = 0, capacity = 8;
  Sym *symbols = xmalloc((size_t)capacity * sizeof *symbols);
#define NEED(symbol)                                                                              \
  do {                                                                                            \
    Sym need_ = (symbol);                                                                         \
    i128 unused_;                                                                                 \
    int known_ = fixed_value_of(c, need_, &unused_);                                              \
    for (int n_ = 0; n_ < count; ++n_)                                                            \
      known_ = known_ || sym_same(symbols[n_], need_);                                            \
    if (!known_) {                                                                                \
      if (count == capacity)                                                                      \
        symbols = xgrow(symbols, (size_t)(capacity *= 2) * sizeof *symbols);                      \
      symbols[count++] = need_;                                                                   \
    }                                                                                             \
  } while (0)
  for (int n = 0; n < d->subscript.count; ++n) {
    const Upper *upper = &c->uppers[d->subscript.levels[n]];
    if (upper->symbolic)
      NEED(upper->symbol);
    else if (!(upper->value >= 1 && upper->value <= smax))
      return fmt("skipped: level %s runs to %s, no value of %d bits", i128s(d->subscript.levels[n]),
                 i128s(upper->value), width);
  }
  for (int g = 0; g < c->guard_count; ++g)
    if (c->guards[g].root == d->root && c->guards[g].dimension == d->dimension)
      for (int n = 0; n < c->guards[g].form.count; ++n)
        NEED(c->guards[g].form.symbols[n]);
  NEED(extent);
#undef NEED
  for (int n = 0; n < c->fixed_count; ++n)
    if (c->fixed_known[n] && c->fixed_value[n] >= mod)
      return fmt("skipped: an extent of %s is no value of %d bits", i128s(c->fixed_value[n]), width);

  /* The levels the subscript reads, in their order. */
  int level_count = d->subscript.count;
  int *levels = xmalloc((size_t)level_count * sizeof *levels);
  i128 *level_coefficient = xmalloc((size_t)level_count * sizeof *level_coefficient);
  for (int n = 0; n < level_count; ++n) {
    int at = n;
    while (at > 0 && levels[at - 1] > (int)d->subscript.levels[n]) {
      levels[at] = levels[at - 1];
      level_coefficient[at] = level_coefficient[at - 1];
      --at;
    }
    levels[at] = (int)d->subscript.levels[n];
    level_coefficient[at] = d->subscript.coefficients[n];
  }

  /* How many values: the symbols' spaces, and smax for every level. */
  i128 *low = xmalloc((size_t)count * sizeof *low), *high = xmalloc((size_t)count * sizeof *high);
  i128 points = 1;
  int countable = 1;
  for (int n = 0; n < count; ++n) {
    low[n] = is_parameter(c, symbols[n]) ? 1 : 0;
    high[n] = is_parameter(c, symbols[n]) ? smax : mod - 1;
    countable = countable && !__builtin_mul_overflow(points, high[n] - low[n] + 1, &points);
  }
  for (int n = 0; n < level_count; ++n)
    countable = countable && !__builtin_mul_overflow(points, smax, &points);
  if (!countable)
    return fmt("skipped: more than 2^127 values at %d bits", width);
  if (points > limit)
    return fmt("skipped: %s values at %d bits", i128s(points), width);

  /* Every conjunct all of whose symbols have a value here: the others only narrow the premise. */
  int *conjuncts = xmalloc((size_t)c->guard_count * sizeof *conjuncts), conjunct_count = 0;
  for (int g = 0; g < c->guard_count; ++g) {
    int every = 1;
    for (int n = -1; n < c->guards[g].form.count; ++n) {
      Sym s = n < 0 ? sym_ext(c->guards[g].root, c->guards[g].dimension) : c->guards[g].form.symbols[n];
      i128 unused;
      int known = fixed_value_of(c, s, &unused);
      for (int m = 0; m < count; ++m)
        known = known || sym_same(symbols[m], s);
      every = every && known;
    }
    if (every)
      conjuncts[conjunct_count++] = g;
  }

  i128 *values = xmalloc((size_t)count * sizeof *values);
  i128 *at = xmalloc((size_t)level_count * sizeof *at), *uppers = xmalloc((size_t)level_count * sizeof *uppers);
#define VALUE_OF(result, symbol)                                                                  \
  do {                                                                                            \
    Sym of_ = (symbol);                                                                           \
    if (!fixed_value_of(c, of_, &(result)))                                                       \
      for (int n_ = 0; n_ < count; ++n_)                                                          \
        if (sym_same(symbols[n_], of_))                                                           \
          (result) = values[n_];                                                                  \
  } while (0)
  for (int n = 0; n < count; ++n)
    values[n] = low[n];
  while (1) {
    int holds = 1;
    for (int k = 0; holds && k < conjunct_count; ++k) {
      const Guard *guard = &c->guards[conjuncts[k]];
      i128 right = pmod(guard->form.constant, mod), left = 0;
      for (int n = 0; n < guard->form.count; ++n) {
        i128 value = 0;
        VALUE_OF(value, guard->form.symbols[n]);
        right = pmod(right + pmod(guard->form.coefficients[n], mod) * value, mod);
      }
      VALUE_OF(left, sym_ext(guard->root, guard->dimension));
      holds = left >= right;
    }
    if (holds) {
      i128 size = 0;
      VALUE_OF(size, extent);
      int empty = 0;
      for (int n = 0; n < level_count; ++n) {
        const Upper *upper = &c->uppers[levels[n]];
        uppers[n] = upper->value;
        if (upper->symbolic)
          VALUE_OF(uppers[n], upper->symbol);
        empty = empty || uppers[n] <= 0;
        at[n] = 0;
      }
      while (!empty) {
        i128 index = pmod(d->subscript.constant, mod);
        for (int n = 0; n < level_count; ++n)
          index = pmod(index + pmod(level_coefficient[n], mod) * at[n], mod);
        if (index >= size) {
          Text with = {0}, where = {0};
          for (int n = 0; n < count; ++n)
            text_put(&with, fmt("%s%s = %s", n ? ", " : "", sym_text(symbols[n]), i128s(values[n])));
          for (int n = 0; n < level_count; ++n)
            text_put(&where, fmt("%s%d = %s", n ? ", " : "", levels[n], i128s(at[n])));
          return fmt("at %d bits, with %s and levels %s, the subscript is %s and the extent %s", width,
                     count ? text_of(&with) : "no symbol", level_count ? text_of(&where) : "none", i128s(index),
                     i128s(size));
        }
        int n = level_count;
        while (n > 0 && ++at[n - 1] == uppers[n - 1])
          at[--n] = 0;
        if (n == 0)
          break;
      }
    }
    int n = count;
    while (n > 0 && ++values[n - 1] > high[n - 1]) {
      values[n - 1] = low[n - 1];
      --n;
    }
    if (n == 0)
      break;
  }
#undef VALUE_OF
  return NULL;
}

static i128 magnitude(i128 x) { return x < 0 ? -x : x; }

/* The least width from 4 to 8 bits whose signed values hold every constant of the claim, or 0. */
static int replay_width(const Claim *c) {
  for (int width = 4; width <= 8; ++width) {
    const i128 most = pow2(width - 1) - 1;
    int fits = 1;
    for (int n = 0; n < c->dim_count; ++n) {
      fits = fits && magnitude(c->dims[n].subscript.constant) <= most;
      for (int m = 0; m < c->dims[n].subscript.count; ++m)
        fits = fits && magnitude(c->dims[n].subscript.coefficients[m]) <= most;
    }
    for (int n = 0; n < c->fixed_count; ++n)
      fits = fits && (!c->fixed_known[n] || c->fixed_value[n] <= most);
    for (int l = 0; l < c->levels; ++l)
      fits = fits && (c->uppers[l].symbolic || c->uppers[l].value <= most);
    for (int g = 0; g < c->guard_count; ++g) {
      fits = fits && magnitude(c->guards[g].form.constant) <= most;
      for (int n = 0; n < c->guards[g].form.count; ++n)
        fits = fits && magnitude(c->guards[g].form.coefficients[n]) <= most;
    }
    if (fits)
      return width;
  }
  return 0;
}

/* ------------------------------------------------------------------------------------ */
/* A claim from a record. Every field read is required.                                 */
/* ------------------------------------------------------------------------------------ */

/* The extents of `memref<AxBx...xELEMENT>`, -1 for `?`; the count in *rank. The script's
 * memref<((?:(?:\?|\d+)x)*)([A-Za-z_][\w]*)>, on the text without its spaces. */
static i128 *extents_of_type(const char *type, int *rank) {
  const char *text = without_spaces(type), *at = text;
  i128 *extents = NULL;
  *rank = 0;
  int good = strncmp(at, "memref<", 7) == 0;
  at += good ? 7 : 0;
  /* The extents: `?x` or digits and `x`, as many as there are. The element type begins with a
   * letter or `_`, so what is no extent is not one of these read short. */
  while (good) {
    const char *begin = at;
    i128 value = -1;
    if (*at == '?')
      ++at;
    else
      while (is_digit(*at))
        ++at;
    if (at == begin || *at != 'x') {
      at = begin;
      break;
    }
    if (*begin != '?' && !digits_value(begin, (size_t)(at - begin), &value))
      good = 0;
    ++at;
    extents = xgrow(extents, (size_t)(*rank + 1) * sizeof *extents);
    extents[(*rank)++] = value;
  }
  good = good && ((*at >= 'a' && *at <= 'z') || (*at >= 'A' && *at <= 'Z') || *at == '_');
  while (good && is_word(*at))
    ++at;
  good = good && at[0] == '>' && at[1] == 0;
  if (!good)
    reject("the root's type `%s` is no memref type this script reads", type);
  return extents;
}

static Sym symbol_of_term(const J *term, const char *where) {
  const char *source = get_str(term, "source", where);
  if (strcmp(source, "argument") == 0)
    return sym_arg(get_int(term, "argument", where));
  if (strcmp(source, "extent") == 0) {
    i128 root = get_int(term, "root", where);
    return sym_ext(root, get_int(term, "dimension", where));
  }
  reject("a term of `%s` has the source `%s`", where, source);
  return sym_arg(0);
}

/* Digits at *at, as a value; moves *at past them. 0 when there are none or they do not fit. */
static int take_number(const char **at, i128 *out) {
  const char *begin = *at;
  while (is_digit(**at))
    ++*at;
  return *at != begin && digits_value(begin, (size_t)(*at - begin), out);
}
/* Digits at *at: moves *at past them. 0 when there are none. */
static int take_digits(const char **at) {
  const char *begin = *at;
  while (is_digit(**at))
    ++*at;
  return *at != begin;
}
static int take_text(const char **at, const char *text) {
  size_t n = strlen(text);
  if (strncmp(*at, text, n) != 0)
    return 0;
  *at += n;
  return 1;
}

/* The script's parse_guard_text: `extent D of root R >= [c * ]symbol + ... + constant`. The
 * right-hand side is cut into parts as its findall cuts it: a part begins at the start of the
 * text or after ` + ` or ` - `, runs to the next of those or to the end, and is not empty; a
 * separator with nothing after it is passed over. 0 when the text is no such statement. */
static int parse_guard_text(const char *text, i128 *root, i128 *dimension, Form *form) {
  const char *at = text;
  if (!take_text(&at, "extent ") || !take_number(&at, dimension) || !take_text(&at, " of root ") ||
      !take_number(&at, root) || !take_text(&at, " >= ") || !*at || strchr(at, '\n'))
    return 0;
  *form = form_constant(0);
  const char *const begin = at;
  while (*at) {
    int factor = 1;
    const char *part = NULL;
    if (at == begin && strncmp(at, " + ", 3) != 0 && strncmp(at, " - ", 3) != 0) {
      part = at;
    } else if (strncmp(at, " + ", 3) == 0 || strncmp(at, " - ", 3) == 0) {
      /* A part of at least one character must follow, and no separator at once. */
      if (at[3] && strncmp(at + 3, " + ", 3) != 0 && strncmp(at + 3, " - ", 3) != 0) {
        factor = at[1] == '-' ? -1 : 1;
        part = at + 3;
      }
    }
    if (!part) {
      ++at;
      continue;
    }
    const char *end = part;
    while (*end && strncmp(end, " + ", 3) != 0 && strncmp(end, " - ", 3) != 0)
      ++end;
    at = end;
    /* The part: [c * ]argument N, [c * ]extent D of root R, or an integer. */
    const char *p = part;
    i128 coefficient = 1, first = 0, second = 0;
    const int negative = *p == '-';
    const char *number = p + negative;
    if (take_number(&number, &coefficient) && number == end) {
      *form = form_plus(*form, form_constant(ck_mul(factor, negative ? -coefficient : coefficient)), 1);
      continue;
    }
    coefficient = 1;
    number = p + negative;
    if (is_digit(*number)) {
      if (!take_number(&number, &coefficient) || !take_text(&number, " * "))
        return 0;
      coefficient = negative ? -coefficient : coefficient;
      p = number;
    } else if (negative) {
      return 0;
    }
    Sym symbol;
    if (take_text(&p, "argument ")) {
      if (!take_number(&p, &first) || p != end)
        return 0;
      symbol = sym_arg(first);
    } else if (take_text(&p, "extent ")) {
      if (!take_number(&p, &first) || !take_text(&p, " of root ") || !take_number(&p, &second) || p != end)
        return 0;
      symbol = sym_ext(second, first);
    } else {
      return 0;
    }
    *form = form_plus(*form, form_term(symbol, ck_mul(factor, coefficient)), 1);
  }
  return 1;
}

/* The script's claim_of_record. */
static Claim *claim_of_record(const J *function, const J *nest) {
  Claim *c = xmalloc(sizeof *c);
  memset(c, 0, sizeof *c);
  const i128 width = get_int(get(nest, "binding", J_OBJ, "nest"), "index_width", "binding");
  if (!(width >= 2 && width <= 64))
    reject("the record's index width is %s", i128s(width));
  c->width = (int)width;
  const J *gemm = get(nest, "gemm", J_OBJ, "nest");
  const J *bounds = get(gemm, "dynamic_bounds", J_OBJ, "gemm");

  const J *roots = get(function, "roots", J_ARR, "function");
  for (size_t number = 0; number < roots->count; ++number) {
    const J *root = roots->items[number];
    if (get_int(root, "root", "roots[]") != (i128)number)
      reject("root %zu of the record's function is numbered %s", number, pystr(member(root, "root")));
    int rank = 0;
    i128 *extents = extents_of_type(get_str(root, "type", "roots[]"), &rank);
    for (int d = 0; d < rank; ++d) {
      const size_t size = (size_t)c->fixed_count + 1;
      c->fixed_root = xgrow(c->fixed_root, size * sizeof *c->fixed_root);
      c->fixed_dimension = xgrow(c->fixed_dimension, size * sizeof *c->fixed_dimension);
      c->fixed_known = xgrow(c->fixed_known, size * sizeof *c->fixed_known);
      c->fixed_value = xgrow(c->fixed_value, size * sizeof *c->fixed_value);
      c->fixed_root[c->fixed_count] = (i128)number;
      c->fixed_dimension[c->fixed_count] = d;
      c->fixed_known[c->fixed_count] = extents[d] >= 0;
      c->fixed_value[c->fixed_count++] = extents[d];
    }
  }

  const J *levels = get(gemm, "levels", J_ARR, "gemm");
  if (levels->count != 3)
    reject("the record has %zu levels, and the claim is of three", levels->count);
  const J *parametric = get(gemm, "parametric_extents", J_ARR, "gemm");
  c->levels = 3;
  c->uppers = xmalloc(3 * sizeof *c->uppers);
  for (int number = 0; number < 3; ++number) {
    const J *level = levels->items[number];
    const char *where = fmt("gemm.levels[%d]", number);
    if (get_int(level, "lower", where) != 0 || get_bool(level, "descending", where))
      reject("level %d of the record is no ascending loop from 0", number);
    const J *stride = member(level, "stride");
    if (stride && !equals_int(stride, 1))
      reject("level %d of the record has the stride %s", number, pystr(stride));
    const J *upper = member(level, "upper");
    if (upper && upper->kind == J_INT) {
      if (upper->beyond)
        reject("`%s.upper` of the record, %s, is an integer beyond 64 bits, which this checker does not read", where,
               upper->text);
      c->uppers[number] = (Upper){0, upper->integer, sym_arg(0)};
      continue;
    }
    const J *extent = NULL;
    size_t entries = 0;
    for (size_t n = 0; n < parametric->count; ++n)
      if (parametric->items[n]->kind == J_OBJ && equals_int(member(parametric->items[n], "level"), number)) {
        if (!entries)
          extent = parametric->items[n];
        ++entries;
      }
    if (entries != 1)
      reject("level %d of the record has no constant upper bound and %zu parametric extents", number, entries);
    where = fmt("gemm.parametric_extents[level %d]", number);
    const J *lower_form = get(extent, "lower_form", J_OBJ, where);
    const J *upper_form = get(extent, "upper_form", J_OBJ, where);
    const J *parameters = get(upper_form, "parameters", J_ARR, fmt("%s.upper_form", where));
    if (!get_bool(extent, "affine", where) || member(extent, "level_bounds") ||
        get_int(lower_form, "constant", where) != 0 || get(lower_form, "parameters", J_ARR, where)->count != 0 ||
        get_int(upper_form, "constant", where) != 0 || parameters->count != 1 ||
        get_int(parameters->items[0], "coefficient", where) != 1)
      reject("level %d of the record runs neither to a constant nor to one parameter taken once", number);
    c->uppers[number] =
        (Upper){1, 0, symbol_of_term(parameters->items[0], fmt("%s.upper_form.parameters", where))};
  }

  const J *views = get(gemm, "views", J_OBJ, "gemm");
  for (int v = 0; v < 3; ++v) {
    const char name[2] = {"CAB"[v], 0};
    const J *view = get(views, name, J_OBJ, "gemm.views");
    const char *where = fmt("gemm.views.%s", name);
    const int proved = get_bool(view, "proved", where);
    const J *affine = member(view, "affine");
    if (!proved || !(affine && affine->kind == J_BOOL && affine->boolean))
      reject("the view of %s has no proved affine closed form", name);
    const i128 root = get_int(get(view, "root", J_OBJ, where), "root", fmt("%s.root", where));
    const J *dimensions = get(view, "dimensions", J_ARR, where);
    size_t rank = 0;
    for (int n = 0; n < c->fixed_count; ++n)
      rank += c->fixed_root[n] == root;
    if (rank != dimensions->count)
      reject("the view of %s has %zu dimensions, and root %s has another rank", name, dimensions->count, i128s(root));
    for (size_t d = 0; d < dimensions->count; ++d) {
      const J *dimension = dimensions->items[d];
      const char *at = fmt("%s.dimensions[%zu]", where, d);
      if (!get_bool(dimension, "affine", at) || get(dimension, "parameters", J_ARR, at)->count != 0)
        reject("dimension %zu of the view of %s is no affine form of the levels alone", d, name);
      Dim dim = {name[0], root, (int)d, {0, 0, NULL, NULL}};
      const J *terms = get(dimension, "levels", J_ARR, at);
      const char *at_levels = fmt("%s.levels", at);
      for (size_t n = 0; n < terms->count; ++n) {
        const i128 level = get_int(terms->items[n], "level", at_levels);
        subscript_add(&dim.subscript, level, get_int(terms->items[n], "coefficient", at_levels));
      }
      dim.subscript.constant = get_int(dimension, "constant", at);
      subscript_drop_zeros(&dim.subscript);
      c->dims = xgrow(c->dims, (size_t)(c->dim_count + 1) * sizeof *c->dims);
      c->dims[c->dim_count++] = dim;
    }
  }

  const J *guards = get(bounds, "runtime_guard", J_ARR, "gemm.dynamic_bounds");
  for (size_t number = 0; number < guards->count; ++number) {
    const J *guard = guards->items[number];
    const char *where = fmt("gemm.dynamic_bounds.runtime_guard[%zu]", number);
    const char *kind = get_str(guard, "kind", where);
    if (strcmp(kind, "extent_at_least") != 0)
      reject("a conjunct of the runtime guard is of the kind `%s`", kind);
    Form form = form_constant(get_int(guard, "constant", where));
    const J *terms = get(guard, "parameters", J_ARR, where);
    for (size_t n = 0; n < terms->count; ++n) {
      const Sym symbol = symbol_of_term(terms->items[n], where);
      form = form_plus(form, form_term(symbol, get_int(terms->items[n], "coefficient", where)), 1);
    }
    const i128 root = get_int(guard, "root", where);
    const i128 dimension = get_int(guard, "dimension", where);
    if (fixed_at(c, root, dimension) < 0)
      reject("a conjunct of the runtime guard is on extent %s of root %s, which the function has not",
             i128s(dimension), i128s(root));
    /* What the record prints of the conjunct is what its numbers say. */
    const char *text = get_str(guard, "text", where);
    i128 said_root = 0, said_dimension = 0;
    Form said;
    if (!parse_guard_text(text, &said_root, &said_dimension, &said) || said_root != root ||
        said_dimension != dimension || said.constant != form.constant || !form_same_terms(said, form))
      reject("conjunct %zu of the runtime guard prints `%s`, and its fields say `%s >= %s`", number, text,
             sym_text(sym_ext(root, dimension)), form_text(form));
    c->guards = xgrow(c->guards, (size_t)(c->guard_count + 1) * sizeof *c->guards);
    c->guards[c->guard_count++] = (Guard){root, dimension, form};
  }
  return c;
}

/* ------------------------------------------------------------------------------------ */
/* The nest, read off the input. One shape; anything else is refused.                   */
/* ------------------------------------------------------------------------------------ */

/* A name and what it stands for in the function: a level, or a constant. Of two of a name the
 * later one counts. */
typedef struct {
  const char *name;
  int level; /* 1: `value` is a level. 0: a constant. */
  i128 value;
} Named;
typedef struct {
  Named *items;
  int count;
} Names;

static const Named *named(const Names *names, const char *name, size_t length) {
  for (int n = names->count; n-- > 0;)
    if (strlen(names->items[n].name) == length && memcmp(names->items[n].name, name, length) == 0)
      return &names->items[n];
  return NULL;
}
static void name_set(Names *names, const char *name, int level, i128 value) {
  names->items = xgrow(names->items, (size_t)(names->count + 1) * sizeof *names->items);
  names->items[names->count++] = (Named){name, level, value};
}

/* The script's parse_affine: a sum of terms `c`, `%v`, `c * %v`, `%v * c`. */
static Subscript parse_affine(const char *text, const Names *values) {
  const char *shown = strip(text, strlen(text));
  /* The tokens: %name, digits, one of - + *. Anything else but a space is not read. */
  typedef struct {
    const char *begin;
    size_t length;
  } Token;
  Token *tokens = xmalloc((strlen(text) + 1) * sizeof *tokens);
  int count = 0;
  for (const char *at = text; *at;) {
    const char *begin = at;
    if (*at == '%' && is_name(at[1])) {
      ++at;
      while (is_name(*at))
        ++at;
    } else if (is_digit(*at)) {
      while (is_digit(*at))
        ++at;
    } else if (*at == '-' || *at == '+' || *at == '*') {
      ++at;
    } else if (*at == ' ') {
      ++at;
      continue;
    } else {
      reject("the nest reader does not read the subscript `%s`", shown);
    }
    tokens[count++] = (Token){begin, (size_t)(at - begin)};
  }
  if (count == 0)
    reject("an empty subscript");
  Subscript out = {0, 0, NULL, NULL};
  int at = 0, sign = 1;
#define IS(index, c) (tokens[index].length == 1 && tokens[index].begin[0] == (c))
  while (at < count) {
    if (IS(at, '+') || IS(at, '-')) {
      sign = IS(at, '+') ? sign : -sign;
      ++at;
      continue;
    }
    i128 factor = 1, level = 0;
    int has_level = 0;
    while (1) {
      if (at >= count || IS(at, '+') || IS(at, '-') || IS(at, '*'))
        reject("the nest reader does not read the subscript `%s`", shown);
      const Token token = tokens[at++];
      if (token.begin[0] == '%') {
        const Named *value = named(values, token.begin + 1, token.length - 1);
        if (!value)
          reject("the subscript `%s` reads %s, neither a counter nor a constant", shown,
                 substr(token.begin, token.length));
        if (!value->level) {
          factor = ck_mul(factor, value->value);
        } else if (!has_level) {
          has_level = 1;
          level = value->value;
        } else {
          reject("the subscript `%s` is not affine", shown);
        }
      } else {
        i128 number = 0;
        if (!digits_value(token.begin, token.length, &number))
          reject("%s", kTooWide);
        factor = ck_mul(factor, number);
      }
      if (at < count && IS(at, '*')) {
        ++at;
        continue;
      }
      break;
    }
    if (!has_level)
      out.constant = ck_add(out.constant, ck_mul(sign, factor));
    else
      subscript_add(&out, level, ck_mul(sign, factor));
    sign = 1;
    if (at < count && !IS(at, '+') && !IS(at, '-'))
      reject("the nest reader does not read the subscript `%s`", shown);
  }
#undef IS
  subscript_drop_zeros(&out);
  return out;
}

typedef struct {
  int store;
  int root;
  int count;
  Subscript *subscripts;
} Access;

typedef struct {
  int root_count;
  const char **root_types;
  Upper uppers[3];
  int access_count;
  Access *accesses;
} Nest;

/* `%name` at *at, the name [\w.$-]+: moves *at past it. */
static int take_name(const char **at, const char **name, size_t *length) {
  if (**at != '%' || !is_name((*at)[1]))
    return 0;
  *name = ++*at;
  while (is_name(**at))
    ++*at;
  *length = (size_t)(*at - *name);
  return 1;
}

/* `[SUBSCRIPTS] : memref<...>` to the end of the line, with the subscripts as long as they
 * can be (the script's greedy `\[(.*)\] : memref<[^>]*>`): the last `] : memref<` after which
 * the line has one `>`, its last character. */
static int take_subscripts(const char *at, const char **subscripts, size_t *length) {
  if (*at != '[')
    return 0;
  const char *begin = at + 1;
  const size_t n = strlen(begin);
  static const char kClose[] = "] : memref<";
  for (const char *close = begin + n; close-- > begin;) {
    if (strncmp(close, kClose, sizeof kClose - 1) != 0)
      continue;
    const char *type = close + sizeof kClose - 1;
    const char *angle = strchr(type, '>');
    if (angle && angle[1] == 0) {
      *subscripts = begin;
      *length = (size_t)(close - begin);
      return 1;
    }
  }
  return 0;
}

/* The script's read_nest. */
static Nest *read_nest(const char *source, const char *name) {
  Nest *nest = xmalloc(sizeof *nest);
  memset(nest, 0, sizeof *nest);
  /* func\.func\s+@NAME\s*\( */
  const char *start = NULL;
  for (const char *at = source; (at = strstr(at, "func.func")) != NULL; ++at) {
    const char *p = at + 9;
    if (!is_space(*p))
      continue;
    while (is_space(*p))
      ++p;
    if (*p != '@' || strncmp(p + 1, name, strlen(name)) != 0)
      continue;
    p += 1 + strlen(name);
    while (is_space(*p))
      ++p;
    if (*p == '(') {
      start = p + 1;
      break;
    }
  }
  if (!start)
    reject("the input has no function @%s", name);
  int depth = 1;
  const char *end = start;
  while (depth) {
    if (!*end)
      reject("the arguments of @%s do not end", name);
    depth += *end == '(' ? 1 : *end == ')' ? -1 : 0;
    ++end;
  }
  /* The arguments: %name : memref<...> or a word, attributes in braces, a comma or the end.
   * An argument is numbered among those that are read. */
  const char *arguments = strip(start, (size_t)(end - 1 - start));
  Names roots = {0}, scalars = {0};
  int number = 0;
  for (const char *at = arguments; *at;) {
    const char *p = at, *argument = NULL, *type = NULL;
    size_t argument_length = 0;
    int good = take_name(&p, &argument, &argument_length);
    while (good && is_space(*p))
      ++p;
    good = good && *p == ':';
    p += good;
    while (good && is_space(*p))
      ++p;
    type = p;
    if (good && strncmp(p, "memref<", 7) == 0 && strchr(p, '>')) {
      p = strchr(p, '>') + 1;
    } else if (good) {
      while (is_word(*p))
        ++p;
      good = p != type;
    }
    const size_t type_length = good ? (size_t)(p - type) : 0;
    while (good && is_space(*p))
      ++p;
    if (good && *p == '{') {
      const char *brace = strchr(p, '}');
      /* Without its closing brace the attributes are not read, and `{` is no comma. */
      good = brace != NULL;
      if (good)
        p = brace + 1;
    }
    while (good && is_space(*p))
      ++p;
    good = good && (*p == ',' || *p == 0);
    if (!good) {
      ++at;
      continue;
    }
    if (strncmp(type, "memref", 6) == 0) {
      name_set(&roots, substr(argument, argument_length), 0, nest->root_count);
      nest->root_types = xgrow(nest->root_types, (size_t)(nest->root_count + 1) * sizeof *nest->root_types);
      nest->root_types[nest->root_count++] = substr(type, type_length);
    } else {
      name_set(&scalars, substr(argument, argument_length), 0, number);
    }
    ++number;
    at = *p == ',' ? p + 1 : p;
  }
  const char *body = strchr(end, '{');
  if (!body)
    reject("the body of @%s does not end", name);
  ++body;
  depth = 1;
  const char *body_end = body;
  while (depth) {
    if (!*body_end)
      reject("the body of @%s does not end", name);
    depth += *body_end == '{' ? 1 : *body_end == '}' ? -1 : 0;
    ++body_end;
  }
  --body_end;

  Names values = {0};
  int uppers = 0, open_loops = 0, closed = 0;
  for (const char *line_begin = body; line_begin <= body_end;) {
    const char *line_end = memchr(line_begin, '\n', (size_t)(body_end - line_begin));
    if (!line_end)
      line_end = body_end;
    /* Without its comment, and stripped. */
    const char *comment = line_begin;
    while (comment + 1 < line_end && !(comment[0] == '/' && comment[1] == '/'))
      ++comment;
    if (comment + 1 >= line_end)
      comment = line_end;
    const char *line = strip(line_begin, (size_t)(comment - line_begin));
    line_begin = line_end + 1;
    if (!*line)
      continue;

    const char *p = line, *a = NULL, *b = NULL, *ignored = NULL;
    size_t an = 0, bn = 0, ignored_length = 0;
    i128 number_value = 0;
    /* %name = arith.constant N : index */
    int negative = 0;
    int is_constant = take_name(&p, &a, &an) && take_text(&p, " = arith.constant ");
    if (is_constant) {
      negative = *p == '-';
      p += negative;
      b = p;
      is_constant = take_digits(&p) && strcmp(p, " : index") == 0;
    }
    if (is_constant && open_loops == 0) {
      /* The digits are a value of 128 bits, or nothing is decided. */
      if (!digits_value(b, (size_t)(p - b), &number_value))
        reject("%s", kTooWide);
      name_set(&values, substr(a, an), 0, negative ? -number_value : number_value);
      continue;
    }
    /* affine.for %i = 0 to (%N | digits) {      scf.for %i = %lo to %hi step %s { */
    p = line;
    int affine_loop = take_text(&p, "affine.for ") && take_name(&p, &a, &an) && take_text(&p, " = 0 to ");
    if (affine_loop) {
      b = p;
      affine_loop = (take_name(&p, &ignored, &ignored_length) || take_digits(&p)) && strcmp(p, " {") == 0;
      bn = (size_t)(p - b);
    }
    p = line;
    const char *lo = NULL, *step = NULL;
    size_t lo_n = 0, step_n = 0;
    int scf_loop = !affine_loop && take_text(&p, "scf.for ") && take_name(&p, &a, &an) && take_text(&p, " = ") &&
                   take_name(&p, &lo, &lo_n) && take_text(&p, " to ");
    if (scf_loop) {
      b = p;
      scf_loop = take_name(&p, &ignored, &ignored_length);
      bn = (size_t)(p - b);
      scf_loop = scf_loop && take_text(&p, " step ") && take_name(&p, &step, &step_n) && strcmp(p, " {") == 0;
    }
    if (affine_loop || scf_loop) {
      if (closed || open_loops != uppers || uppers == 3)
        reject("the nest reader reads three perfectly nested loops, and @%s has another shape", name);
      /* A token's constant: of a name, the constant it was given; of digits, their value. */
      const Named *from = scf_loop ? named(&values, lo, lo_n) : NULL;
      const Named *by = scf_loop ? named(&values, step, step_n) : NULL;
      if (scf_loop && (!from || from->level || from->value != 0 || !by || by->level || by->value != 1))
        reject("a loop of @%s does not run from 0 by 1", name);
      const char *bound = substr(b, bn);
      const Named *constant = bound[0] == '%' ? named(&values, bound + 1, bn - 1) : NULL;
      if (bound[0] != '%') {
        if (!digits_value(bound, bn, &number_value))
          reject("%s", kTooWide);
        nest->uppers[uppers] = (Upper){0, number_value, sym_arg(0)};
      } else if (constant && !constant->level) {
        nest->uppers[uppers] = (Upper){0, constant->value, sym_arg(0)};
      } else if (named(&scalars, bound + 1, bn - 1)) {
        nest->uppers[uppers] = (Upper){1, 0, sym_arg(named(&scalars, bound + 1, bn - 1)->value)};
      } else {
        reject("a loop of @%s runs to %s, neither a constant nor an argument of the function", name, bound);
      }
      name_set(&values, substr(a, an), 1, uppers);
      ++uppers;
      ++open_loops;
      continue;
    }
    /* %x = (affine|memref).load %A[...] : memref<...>     (affine|memref).store %x, %A[...] : memref<...> */
    p = line;
    const char *subscripts = NULL;
    size_t subscripts_length = 0;
    const int load = take_name(&p, &ignored, &ignored_length) && take_text(&p, " = ") &&
                     (take_text(&p, "affine") || take_text(&p, "memref")) && take_text(&p, ".load ") &&
                     take_name(&p, &a, &an) && take_subscripts(p, &subscripts, &subscripts_length);
    p = line;
    const int store = !load && (take_text(&p, "affine") || take_text(&p, "memref")) && take_text(&p, ".store ") &&
                      take_name(&p, &ignored, &ignored_length) && take_text(&p, ", ") && take_name(&p, &a, &an) &&
                      take_subscripts(p, &subscripts, &subscripts_length);
    if (load || store) {
      if (open_loops != 3 || closed)
        reject("an access of @%s is not in the innermost of three loops", name);
      const Named *root = named(&roots, a, an);
      if (!root)
        reject("an access of @%s is of %%%s, no memref argument of the function", name, substr(a, an));
      Access access = {store, (int)root->value, 0, NULL};
      const char *list = substr(subscripts, subscripts_length);
      for (const char *part = list;;) {
        const char *comma = strchr(part, ',');
        const char *one = substr(part, comma ? (size_t)(comma - part) : strlen(part));
        access.subscripts = xgrow(access.subscripts, (size_t)(access.count + 1) * sizeof *access.subscripts);
        access.subscripts[access.count++] = parse_affine(one, &values);
        if (!comma)
          break;
        part = comma + 1;
      }
      nest->accesses = xgrow(nest->accesses, (size_t)(nest->access_count + 1) * sizeof *nest->accesses);
      nest->accesses[nest->access_count++] = access;
      continue;
    }
    if (strcmp(line, "}") == 0) {
      --open_loops;
      closed = 1;
      if (open_loops < 0)
        reject("the braces of @%s do not match", name);
      continue;
    }
    /* %x = arith.(mul|add)(f|i) %a, %b [ word<words,and,commas>]... : word */
    p = line;
    int operation = take_name(&p, &ignored, &ignored_length) && take_text(&p, " = arith.") &&
                    (take_text(&p, "mul") || take_text(&p, "add")) && (*p == 'f' || *p == 'i') && (++p, 1) &&
                    take_text(&p, " ") && take_name(&p, &ignored, &ignored_length) && take_text(&p, ", ") && take_name(&p, &ignored, &ignored_length);
    while (operation && p[0] == ' ' && is_word(p[1])) {
      const char *q = p + 1;
      while (is_word(*q))
        ++q;
      if (*q != '<')
        break;
      const char *inside = ++q;
      while (is_word(*q) || *q == ',')
        ++q;
      if (q == inside || *q != '>')
        break;
      p = q + 1;
    }
    if (operation && take_text(&p, " : ") && is_word(*p)) {
      while (is_word(*p))
        ++p;
      operation = *p == 0;
    } else {
      operation = 0;
    }
    if (operation) {
      if (open_loops != 3)
        reject("an operation of @%s is outside the innermost loop", name);
      continue;
    }
    if (strcmp(line, "return") == 0 && open_loops == 0)
      continue;
    reject("the nest reader does not read `%s`", line);
  }
  if (uppers != 3 || open_loops != 0)
    reject("the nest reader reads three perfectly nested loops, and @%s has another shape", name);
  return nest;
}

/* A list of subscripts as Python prints a list of (constant, {level: coefficient}). */
static const char *show_access(i128 root, const Subscript *subscripts, int count) {
  Text out = {0};
  text_put(&out, fmt("root %s [", i128s(root)));
  for (int n = 0; n < count; ++n) {
    text_put(&out, fmt("%s(%s, {", n ? ", " : "", i128s(subscripts[n].constant)));
    for (int m = 0; m < subscripts[n].count; ++m)
      text_put(&out, fmt("%s%s: %s", m ? ", " : "", i128s(subscripts[n].levels[m]),
                         i128s(subscripts[n].coefficients[m])));
    text_put(&out, "})");
  }
  text_put(&out, "]");
  return text_of(&out);
}

static const char *show_uppers(const Upper *uppers, int count) {
  Text out = {0};
  text_put(&out, "[");
  for (int n = 0; n < count; ++n) {
    if (n)
      text_put(&out, ", ");
    if (uppers[n].symbolic)
      repr_string(&out, sym_text(uppers[n].symbol));
    else
      text_put(&out, i128s(uppers[n].value));
  }
  text_put(&out, "]");
  return text_of(&out);
}

static const char *show_strings(const char **strings, int count) {
  Text out = {0};
  text_put(&out, "[");
  for (int n = 0; n < count; ++n) {
    if (n)
      text_put(&out, ", ");
    repr_string(&out, strings[n]);
  }
  text_put(&out, "]");
  return text_of(&out);
}

static int same_access(i128 root_a, const Subscript *a, int count_a, i128 root_b, const Subscript *b, int count_b) {
  if (root_a != root_b || count_a != count_b)
    return 0;
  for (int n = 0; n < count_a; ++n)
    if (!subscript_same(&a[n], &b[n]))
      return 0;
  return 1;
}

/* The script's compare_with_input: rejects unless the record's levels and views are those of
 * the input. */
static void compare_with_input(const Claim *c, const J *function, const J *nest_record, const char *source) {
  const i128 ordinal = get_int(nest_record, "nest", "nest");
  if (ordinal != 0)
    reject("the nest reader reads functions of one nest, and this is nest %s", i128s(ordinal));
  const Nest *nest = read_nest(source, get_str(function, "function", "function"));
  const J *roots = member(function, "roots");
  const char **recorded = xmalloc(roots->count * sizeof *recorded);
  for (size_t n = 0; n < roots->count; ++n)
    recorded[n] = without_spaces(get_str(roots->items[n], "type", "roots[]"));
  int same = (size_t)nest->root_count == roots->count;
  for (int n = 0; same && n < nest->root_count; ++n)
    same = strcmp(without_spaces(nest->root_types[n]), recorded[n]) == 0;
  if (!same)
    reject("the roots of the input are %s, and the record's are %s", show_strings(nest->root_types, nest->root_count),
           show_strings(recorded, (int)roots->count));
  for (size_t n = 0; n < roots->count; ++n) {
    const J *origin = member(roots->items[n], "origin");
    if (!origin || origin->kind != J_STR || strcmp(origin->text, "argument") != 0)
      reject("a root of the record is no argument of the function, and the nest reader reads arguments");
  }
  same = c->levels == 3;
  for (int l = 0; same && l < 3; ++l)
    same = nest->uppers[l].symbolic == c->uppers[l].symbolic &&
           (nest->uppers[l].symbolic ? sym_same(nest->uppers[l].symbol, c->uppers[l].symbol)
                                     : nest->uppers[l].value == c->uppers[l].value);
  if (!same)
    reject("the levels of the input run to %s, and the record's to %s", show_uppers(nest->uppers, 3),
           show_uppers(c->uppers, c->levels));
  int stores = 0, loads = 0;
  for (int n = 0; n < nest->access_count; ++n)
    if (nest->accesses[n].store)
      ++stores;
    else
      ++loads;
  if (stores != 1 || loads != 3)
    reject("the nest has %d stores and %d loads, and a multiply-accumulate has 1 and 3", stores, loads);

  /* The record's views: per view, its root and the subscripts of its dimensions. */
  Subscript *view[3] = {NULL, NULL, NULL};
  int view_count[3] = {0, 0, 0};
  i128 view_root[3] = {0, 0, 0};
  for (int n = 0; n < c->dim_count; ++n) {
    const int v = c->dims[n].view == 'C' ? 0 : c->dims[n].view == 'A' ? 1 : 2;
    view[v] = xgrow(view[v], (size_t)(view_count[v] + 1) * sizeof *view[v]);
    view[v][view_count[v]++] = c->dims[n].subscript;
    view_root[v] = c->dims[n].root;
  }
  for (int v = 0; v < 3; ++v)
    if (view_count[v] == 0)
      reject("the view of %c has no dimension, and the nest reader compares subscripts", "CAB"[v]);

  const Access *target = NULL;
  const Access *rest[3];
  int rest_count = 0;
  for (int n = 0; n < nest->access_count; ++n) {
    if (nest->accesses[n].store)
      target = &nest->accesses[n];
    else
      rest[rest_count++] = &nest->accesses[n];
  }
  if (!same_access(target->root, target->subscripts, target->count, view_root[0], view[0], view_count[0]))
    reject("the input stores to %s, and the record's view of C is %s",
           show_access(target->root, target->subscripts, target->count), show_access(view_root[0], view[0], view_count[0]));
  int loaded = -1;
  for (int n = 0; loaded < 0 && n < 3; ++n)
    if (same_access(rest[n]->root, rest[n]->subscripts, rest[n]->count, target->root, target->subscripts,
                    target->count))
      loaded = n;
  if (loaded < 0)
    reject("the input does not load the cell it stores to");
  const Access *first = rest[loaded == 0 ? 1 : 0], *second = rest[loaded == 2 ? 1 : 2];
#define IS_VIEW(access, v)                                                                        \
  same_access((access)->root, (access)->subscripts, (access)->count, view_root[v], view[v], view_count[v])
  if (!(IS_VIEW(first, 1) && IS_VIEW(second, 2)) && !(IS_VIEW(second, 1) && IS_VIEW(first, 2)))
    reject("the input loads %s and %s, and the record's views of A and B are %s and %s",
           show_access(first->root, first->subscripts, first->count),
           show_access(second->root, second->subscripts, second->count),
           show_access(view_root[1], view[1], view_count[1]), show_access(view_root[2], view[2], view_count[2]));
#undef IS_VIEW
}

/* ------------------------------------------------------------------------------------ */
/* The certificate, and one nest.                                                       */
/* ------------------------------------------------------------------------------------ */

typedef struct {
  const char *digest;
  int count;
  const char **rules;
  i128 *widths;
} Certificate;

/* The quoted text at *at, to its closing quote: moves *at past the quote. */
static int take_quoted(const char **at, const char **text) {
  const char *close = strchr(*at, '"');
  if (!close)
    return 0;
  *text = substr(*at, (size_t)(close - *at));
  *at = close + 1;
  return 1;
}

/* The script's read_certificate: GEMM_RULE_TABLE_DIGEST("...") and every
 * GEMM_VERIFIED_RULE("id", "element", width, queries). NULL when there is no digest. */
static Certificate *read_certificate(const char *text) {
  Certificate *out = xmalloc(sizeof *out);
  memset(out, 0, sizeof *out);
  static const char kDigest[] = "GEMM_RULE_TABLE_DIGEST(\"", kRule[] = "GEMM_VERIFIED_RULE(\"";
  for (const char *at = text; !out->digest && (at = strstr(at, kDigest)) != NULL; ++at) {
    const char *p = at + sizeof kDigest - 1, *digest = NULL;
    if (take_quoted(&p, &digest) && *p == ')')
      out->digest = digest;
  }
  if (!out->digest)
    return NULL;
  for (const char *at = text; (at = strstr(at, kRule)) != NULL; ++at) {
    const char *p = at + sizeof kRule - 1, *rule = NULL, *element = NULL;
    i128 width = 0, queries = 0;
    if (take_quoted(&p, &rule) && take_text(&p, ", \"") && take_quoted(&p, &element) && take_text(&p, ", ") &&
        take_number(&p, &width) && take_text(&p, ", ") && take_number(&p, &queries) && *p == ')') {
      out->rules = xgrow(out->rules, (size_t)(out->count + 1) * sizeof *out->rules);
      out->widths = xgrow(out->widths, (size_t)(out->count + 1) * sizeof *out->widths);
      out->rules[out->count] = rule;
      out->widths[out->count++] = width;
    }
  }
  return out;
}

/* The script's check_proof_source: where the record says the proof was made, consistent with
 * itself and with the certificate. */
static const char *check_proof_source(const Claim *c, const J *bounds, const Certificate *certificate) {
  const char *by = get_str(bounds, "verified_by", "gemm.dynamic_bounds");
  if (strcmp(by, "live_z3") == 0) {
    if (member(bounds, "verified_rule"))
      reject("the record says live_z3 and carries a `verified_rule`");
    return "live_z3";
  }
  if (strcmp(by, "offline_rule_spec") != 0)
    reject("`gemm.dynamic_bounds.verified_by` is `%s`", by);
  const char *where = "gemm.dynamic_bounds.verified_rule";
  const J *rule = get(bounds, "verified_rule", J_OBJ, "gemm.dynamic_bounds");
  const i128 width = get_int(rule, "index_width", where);
  if (width != c->width)
    reject("the rule was verified at %s bits, and the record's claims are at %d", i128s(width), c->width);
  const J *names = get(rule, "rules", J_ARR, where);
  int named_all = names->count != 0;
  for (size_t n = 0; n < names->count; ++n)
    named_all = named_all && names->items[n]->kind == J_STR;
  if (!named_all)
    reject("`%s.rules` names no rule", where);
  const J *obligations = member(member(bounds, "in_bounds"), "obligations");
  static const char kAnswer[] = "not asked: an instance of rule ";
  for (size_t n = 0; n < obligations->count; ++n) {
    const J *answer = member(obligations->items[n], "answer");
    int instance = 0;
    if (answer && answer->kind == J_STR && strncmp(answer->text, kAnswer, sizeof kAnswer - 1) == 0)
      for (size_t m = 0; m < names->count; ++m)
        instance = instance || strcmp(answer->text + sizeof kAnswer - 1, names->items[m]->text) == 0;
    /* The script's (.+): a rule's name with a line break in it is no match. */
    if (instance && (answer->text[sizeof kAnswer - 1] == 0 || strchr(answer->text + sizeof kAnswer - 1, '\n')))
      instance = 0;
    if (!instance)
      reject("an obligation's answer is `%s`, no instance of a rule of `%s.rules`", pystr(answer), where);
  }
  if (!certificate)
    reject("the claim is by a rule the build verified, and no --certificate is given to compare it with");
  const char *table = get_str(rule, "rule_table", where);
  if (strcmp(table, certificate->digest) != 0)
    reject("the record's rule table is %s, and the certificate's is %s", table, certificate->digest);
  Text listed = {0};
  for (size_t n = 0; n < names->count; ++n) {
    int verified = 0;
    for (int m = 0; m < certificate->count; ++m)
      verified = verified || (strcmp(certificate->rules[m], names->items[n]->text) == 0 &&
                              certificate->widths[m] == c->width);
    if (!verified)
      reject("the certificate does not list rule %s at %d bits", names->items[n]->text, c->width);
    text_put(&listed, fmt("%s%s", n ? ", " : "", names->items[n]->text));
  }
  return fmt("offline_rule_spec (%s), in the certificate", text_of(&listed));
}

static int compare_texts(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }

/* The script's check_nest: 1 for a claim confirmed, 0 for a nest without one, with what to
 * print in *text. Rejects a claim that is not confirmed. */
static int check_nest(const J *function, const J *nest, const char *source, const Certificate *certificate,
                      const char **text) {
  const J *gemm = member(nest, "gemm");
  if (member(nest, "rule_rewrites")) {
    const J *status = member(nest, "status"), *skipped = member(nest, "checkers_skipped");
    if (!status || status->kind != J_STR || strcmp(status->text, "NOT_VERIFIED") != 0 || !skipped ||
        skipped->kind != J_BOOL || !skipped->boolean)
      reject("the record carries `rule_rewrites` and is not NOT_VERIFIED with the checkers skipped");
    *text = "no in-bounds claim; `rule_rewrites` is NOT CHECKED here";
    return 0;
  }
  if (!gemm || gemm->kind != J_OBJ || !member(gemm, "dynamic_bounds")) {
    *text = "no in-bounds claim";
    return 0;
  }
  const J *bounds = member(gemm, "dynamic_bounds");
  const char *in = "gemm.dynamic_bounds.in_bounds";
  const J *in_bounds = get(bounds, "in_bounds", J_OBJ, "gemm.dynamic_bounds");
  const char *status = get_str(in_bounds, "status", in);
  const char *tier = get_str(in_bounds, "tier", in);
  if (strcmp(status, "PROVEN") != 0) {
    /* At the tier SYMBOLIC the script does not ask that the conjuncts be a list: it counts
     * them, whatever they are, and stops with an exception when they are not there or have no
     * length. Here those two are a rejection. */
    const int symbolic = strcmp(tier, "SYMBOLIC") == 0;
    const J *conjuncts = member(bounds, "runtime_guard");
    if (!symbolic || !conjuncts || (conjuncts->kind != J_STR && conjuncts->kind != J_OBJ))
      conjuncts = get(bounds, "runtime_guard", J_ARR, "gemm.dynamic_bounds");
    const size_t conjunct_count = python_length(conjuncts);
    if (symbolic || conjunct_count != 0)
      reject("in_bounds is %s at %s with %zu conjuncts of a guard: a claim that is not made carries neither", status,
             tier, conjunct_count);
    *text = fmt("in_bounds is %s: no claim is made", status);
    return 0;
  }
  if (strcmp(tier, "SYMBOLIC") != 0)
    reject("in_bounds is PROVEN at the tier %s", tier);
  const i128 at_least = get_int(in_bounds, "parameters_at_least", in);
  if (at_least != 1)
    reject("in_bounds is of parameters that are at least %s, and this script checks the claim at 1", i128s(at_least));
  const Claim *c = claim_of_record(function, nest);

  /* The obligations the record lists: one per subscript, in the order C, A, B, each proved. */
  const J *obligations = get(in_bounds, "obligations", J_ARR, in);
  if (obligations->count != (size_t)c->dim_count)
    reject("in_bounds lists %zu obligations, and the views have %d subscripts", obligations->count, c->dim_count);
  const J *views = member(gemm, "views");
  for (int n = 0; n < c->dim_count; ++n) {
    const Dim *dim = &c->dims[n];
    const J *obligation = obligations->items[n];
    const char *where = "gemm.dynamic_bounds.in_bounds.obligations[]";
    const char view_name[2] = {dim->view, 0};
    const char *said_view = get_str(obligation, "view", where);
    const i128 said_dimension = get_int(obligation, "dimension", where);
    if (strcmp(said_view, view_name) != 0 || said_dimension != dim->dimension)
      reject("an obligation is of dimension %s of %s where %s is expected", i128s(said_dimension), said_view,
             dim_where(dim));
    if (!get_bool(obligation, "proved", where))
      reject("in_bounds is PROVEN, and its obligation of %s is not proved", dim_where(dim));
    const J *form = member(member(member(views, view_name), "dimensions")->items[dim->dimension], "form");
    const char *index = get_str(obligation, "index", where);
    if (!form || form->kind != J_STR || strcmp(index, form->text) != 0)
      reject("the obligation of %s is about `%s`, and the view's form is `%s`", dim_where(dim), index, pystr(form));
    const int key = fixed_at(c, dim->root, dim->dimension);
    const char *expected =
        c->fixed_known[key] ? i128s(c->fixed_value[key]) : sym_text(sym_ext(dim->root, dim->dimension));
    const char *extent = get_str(obligation, "extent", where);
    if (strcmp(extent, expected) != 0)
      reject("the obligation of %s compares with `%s`, and the root's extent is `%s`", dim_where(dim), extent,
             expected);
    if (get_bool(obligation, "without_guard", where) && !try_integer_check(c, dim, c->width, 0, NULL))
      reject("the record says %s needs no guard: %s", dim_where(dim), reject_text);
  }

  const char *proof_source = check_proof_source(c, bounds, certificate);
  if (source)
    compare_with_input(c, function, nest, source);

  int by_guard = 0;
  for (int n = 0; n < c->dim_count; ++n)
    by_guard += strncmp(integer_check(c, &c->dims[n], c->width, 1), "the conjunct", 12) == 0;
  /* The decision, checked against the claim's definition. */
  const int replay = c->width <= 8 ? c->width : replay_width(c);
  int replayed = 0, skipped_count = 0;
  const char **skipped = xmalloc((size_t)(c->dim_count + 1) * sizeof *skipped);
  if (!replay) {
    skipped[skipped_count++] = "no width of 8 bits or fewer holds the claim's constants";
  } else {
    for (int n = 0; n < c->dim_count; ++n) {
      const Dim *dim = &c->dims[n];
      /* Not shown at the small width: nothing to compare. */
      if (replay != c->width && !try_integer_check(c, dim, replay, 1, NULL))
        continue;
      const char *found = brute_check(c, dim, replay, BRUTE_LIMIT);
      if (!found)
        ++replayed;
      else if (strncmp(found, "skipped", 7) == 0)
        skipped[skipped_count++] = found;
      else
        reject("THIS SCRIPT DISAGREES WITH ITSELF on %s: the integer check accepts and the enumeration finds %s",
               dim_where(dim), found);
    }
  }
  Text out = {0};
  text_put(&out, fmt("in_bounds CONFIRMED at %d bits: %d subscripts, %d by a conjunct of the guard; ", c->width,
                     c->dim_count, by_guard));
  text_put(&out, replay ? fmt("%d replayed by enumeration at %d bits", replayed, replay) : "none replayed");
  if (skipped_count) {
    /* Each reason once, in the order of their text. */
    qsort(skipped, (size_t)skipped_count, sizeof *skipped, compare_texts);
    text_put(&out, " (");
    for (int n = 0, printed = 0; n < skipped_count; ++n)
      if (n == 0 || strcmp(skipped[n], skipped[n - 1]) != 0)
        text_put(&out, fmt("%s%s", printed++ ? "; " : "", skipped[n]));
    text_put(&out, ")");
  }
  text_put(&out, fmt("; proof source %s; ", proof_source));
  text_put(&out, source ? "levels and views are the input's" : "levels and views NOT compared with the input");
  *text = text_of(&out);
  return 1;
}

/* check_nest, with its rejection caught: 1 confirmed, 0 no claim (both with *text), -1
 * rejected (reject_text). */
static int try_check_nest(const J *function, const J *nest, const char *source, const Certificate *certificate,
                          const char **text) {
  jmp_buf here;
  jmp_buf *outer = handler;
  handler = &here;
  if (setjmp(here) == 0) {
    const int outcome = check_nest(function, nest, source, certificate, text);
    handler = outer;
    return outcome;
  }
  handler = outer;
  return -1;
}

/* ------------------------------------------------------------------------------------ */
/* --self-test: the integer check against the enumeration, on random claims.            */
/* ------------------------------------------------------------------------------------ */

static uint64_t random_state;
/* splitmix64. */
static uint64_t random_next(void) {
  uint64_t z = (random_state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
/* A value from low to high, both included. */
static int random_in(int low, int high) { return low + (int)(random_next() % (uint64_t)(high - low + 1)); }
static int random_of(const int *choices, int count) { return choices[random_in(0, count - 1)]; }

static int self_test(int count, uint64_t seed) {
  random_state = seed;
  int accepted = 0, rejected_false = 0, rejected_true = 0;
  for (int number = 0; number < count; ++number) {
    Claim c;
    memset(&c, 0, sizeof c);
    c.width = random_in(4, 5);
    const Sym symbols[2] = {sym_arg(3), sym_arg(4)};
    Upper uppers[3];
    for (int l = 0; l < 3; ++l)
      uppers[l] = random_in(1, 10) <= 4 ? (Upper){0, random_in(1, 5), sym_arg(0)}
                                        : (Upper){1, 0, symbols[random_in(0, 1)]};
    c.levels = 3;
    c.uppers = uppers;
    i128 fixed_root = 0, fixed_value = -1;
    int fixed_dimension = 0, fixed_known = random_in(1, 3) == 3;
    if (fixed_known)
      fixed_value = random_in(1, (1 << c.width) - 1);
    c.fixed_count = 1;
    c.fixed_root = &fixed_root;
    c.fixed_dimension = &fixed_dimension;
    c.fixed_known = &fixed_known;
    c.fixed_value = &fixed_value;
    static const int kCoefficients[] = {-2, -1, -1, 1, 1, 1, 2}, kGuardCoefficients[] = {-1, 1, 1, 2},
                     kGuards[] = {0, 1, 1, 2};
    Dim dim = {'A', 0, 0, {random_in(-2, 6), 0, NULL, NULL}};
    const int first = random_in(0, 2), two = random_in(1, 3) == 3;
    subscript_add(&dim.subscript, first, random_of(kCoefficients, 7));
    if (two)
      subscript_add(&dim.subscript, (first + random_in(1, 2)) % 3, random_of(kCoefficients, 7));
    c.dim_count = 1;
    c.dims = &dim;
    Guard guards[2];
    c.guard_count = random_of(kGuards, 4);
    c.guards = guards;
    /* Small numbers: nothing here leaves 128 bits, and reject() without a handler ends the run. */
    for (int g = 0; g < c.guard_count; ++g) {
      Form form = form_constant(random_in(-3, 6));
      for (int s = 0; s < 2; ++s)
        if (random_in(1, 10) <= 6)
          form = form_plus(form, form_term(symbols[s], random_of(kGuardCoefficients, 4)), 1);
      guards[g] = (Guard){0, 0, form};
    }
    const int accepts = try_integer_check(&c, &dim, c.width, 1, NULL);
    const char *found = brute_check(&c, &dim, c.width, (i128)1000000000);
    if (found && strncmp(found, "skipped", 7) == 0) {
      if (accepts) {
        printf("self-test %d: the integer check accepts a claim the enumeration skips: %s\n", number, found);
        return 1;
      }
      continue;
    }
    if (accepts && found) {
      printf("self-test %d: UNSOUND: the integer check accepts, and %s\n", number, found);
      printf("  uppers %s fixed %s subscript %s guards", show_uppers(uppers, 3),
             fixed_known ? i128s(fixed_value) : "None", show_access(0, &dim.subscript, 1));
      for (int g = 0; g < c.guard_count; ++g)
        printf(" [%s]", form_text(guards[g].form));
      printf("\n");
      return 1;
    }
    accepted += accepts;
    rejected_false += !accepts && found;
    rejected_true += !accepts && !found;
  }
  printf("self-test: %d random claims at 4 and 5 bits (seed %llu): %d accepted, each of them true by enumeration; "
         "%d rejected and false; %d rejected though true (the integer check is sufficient, not necessary)\n",
         count, (unsigned long long)seed, accepted, rejected_false, rejected_true);
  if (accepted == 0 || rejected_false == 0) {
    printf("self-test: the random claims do not cover both outcomes\n");
    return 1;
  }
  return 0;
}

/* ------------------------------------------------------------------------------------ */
/* The command line.                                                                    */
/* ------------------------------------------------------------------------------------ */

/* A whole file, with a 0 after it; NULL and errno when it cannot be read. A 0 inside it is an
 * error too: no file of records and no input has one. */
static char *read_file(const char *path, size_t *length) {
  FILE *file = fopen(path, "rb");
  if (!file)
    return NULL;
  char *text = NULL;
  size_t size = 0, capacity = 0;
  while (1) {
    if (size + 65536 + 1 > capacity) {
      capacity = (size + 65536 + 1) * 2;
      text = xgrow(text, capacity);
    }
    size_t got = fread(text + size, 1, 65536, file);
    size += got;
    if (got < 65536)
      break;
  }
  const int failed = ferror(file);
  fclose(file);
  if (failed || memchr(text, 0, size)) {
    errno = failed ? EIO : EILSEQ;
    return NULL;
  }
  text[size] = 0;
  *length = size;
  return text;
}

static int usage(void) {
  fputs("check_nest_records: give RECORDS and one of --mlir INPUT and --record-only\n", stderr);
  return 2;
}

int main(int argc, char **argv) {
  const char *records = NULL, *mlir = NULL, *only = NULL, *certificate_path = NULL;
  int record_only = 0, want_self_test = 0, self_test_count = 4000;
  uint64_t seed = 20261212;
  for (int n = 1; n < argc; ++n) {
    const char *argument = argv[n], *value = NULL;
    /* --option VALUE, or --option=VALUE. */
    static const char *const kWithValue[] = {"--mlir", "--function", "--certificate", "--self-test-count", "--seed"};
    int option = -1;
    for (int k = 0; k < 5; ++k) {
      const size_t length = strlen(kWithValue[k]);
      if (strcmp(argument, kWithValue[k]) == 0) {
        option = k;
        value = n + 1 < argc ? argv[++n] : NULL;
      } else if (strncmp(argument, kWithValue[k], length) == 0 && argument[length] == '=') {
        option = k;
        value = argument + length + 1;
      }
    }
    if (option >= 0) {
      if (!value) {
        fprintf(stderr, "check_nest_records: %s takes a value\n", argument);
        return 2;
      }
      if (option == 0)
        mlir = value;
      else if (option == 1)
        only = value;
      else if (option == 2)
        certificate_path = value;
      else {
        char *end = NULL;
        errno = 0;
        const unsigned long long number = strtoull(value, &end, 10);
        if (errno || !*value || *end || (option == 3 && number > 100000000ull)) {
          fprintf(stderr, "check_nest_records: %s is no count\n", value);
          return 2;
        }
        if (option == 3)
          self_test_count = (int)number;
        else
          seed = number;
      }
    } else if (strcmp(argument, "--record-only") == 0) {
      record_only = 1;
    } else if (strcmp(argument, "--self-test") == 0) {
      want_self_test = 1;
    } else if (argument[0] == '-' && argument[1]) {
      fprintf(stderr, "check_nest_records: unrecognized option %s\n", argument);
      return 2;
    } else if (!records) {
      records = argument;
    } else {
      fprintf(stderr, "check_nest_records: unrecognized argument %s\n", argument);
      return 2;
    }
  }
  if (want_self_test)
    return self_test(self_test_count, seed);
  if (!records || (mlir != NULL && *mlir != 0) == record_only)
    return usage();

  size_t length = 0;
  const char *text = read_file(records, &length);
  if (!text) {
    fprintf(stderr, "check_nest_records: cannot read %s: %s\n", records, strerror(errno));
    return 2;
  }
  const char *error = NULL;
  const J *document = json_parse(text, length, &error);
  if (!document) {
    fprintf(stderr, "check_nest_records: %s is no JSON: %s\n", records, error);
    return 2;
  }
  const char *source = NULL;
  if (mlir && *mlir && !(source = read_file(mlir, &length))) {
    fprintf(stderr, "check_nest_records: cannot read %s: %s\n", mlir, strerror(errno));
    return 2;
  }
  const Certificate *certificate = NULL;
  if (certificate_path && *certificate_path) {
    const char *inc = read_file(certificate_path, &length);
    if (!inc) {
      fprintf(stderr, "check_nest_records: cannot read %s: %s\n", certificate_path, strerror(errno));
      return 2;
    }
    if (!(certificate = read_certificate(inc))) {
      fprintf(stderr, "check_nest_records: %s has no GEMM_RULE_TABLE_DIGEST\n", certificate_path);
      return 2;
    }
  }
  if (document->kind != J_ARR) {
    fprintf(stderr, "check_nest_records: %s is no array of function objects\n", records);
    return 2;
  }

  int confirmed = 0, rejected = 0, none = 0;
  for (size_t f = 0; f < document->count; ++f) {
    const J *function = document->items[f];
    const J *name = member(function, "function");
    if (only && *only && !(name && name->kind == J_STR && strcmp(name->text, only) == 0))
      continue;
    const char *shown = pystr(name);
    const J *schema = member(function, "schema"), *nests = member(function, "nests");
    const char *why = NULL;
    if (function->kind != J_OBJ)
      why = "a function object of the record is no object";
    else if (!schema || schema->kind != J_STR || strcmp(schema->text, "generalized-gemm-nest/2") != 0)
      why = fmt("the function object is of the format %s", pystr(schema));
    else if (!nests)
      why = "the record has no `function.nests`";
    else if (nests->kind != J_ARR)
      why = "`function.nests` of the record is no list";
    if (why) {
      printf("function %s: REJECTED: %s\n", shown, why);
      ++rejected;
      continue;
    }
    for (size_t n = 0; n < nests->count; ++n) {
      const J *nest = nests->items[n];
      const char *where = fmt("nest %s of %s", nest->kind == J_OBJ ? pystr(member(nest, "nest")) : "?", shown);
      if (nest->kind != J_OBJ) {
        printf("%s: REJECTED: a nest of the record is no object\n", where);
        ++rejected;
        continue;
      }
      const char *said = NULL;
      const int outcome = try_check_nest(function, nest, source, certificate, &said);
      if (outcome < 0) {
        printf("%s: REJECTED: %s\n", where, reject_text);
        ++rejected;
        continue;
      }
      printf("%s: %s\n", where, said);
      confirmed += outcome == 1;
      none += outcome == 0;
    }
  }
  printf("// %d confirmed, %d rejected, %d without a claim; NOT CHECKED here: the record's status, the "
         "ordered fold, Theorem 13 and the views' proofs\n",
         confirmed, rejected, none);
  return rejected ? 1 : 0;
}
