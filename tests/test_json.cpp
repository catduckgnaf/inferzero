// CPU-only checks of src/json.h on input a client can send: numbers must be whole tokens, \u escapes four hex
// digits, a repeated key keeps its last value (in linear time), non-finite numbers serialize as null and as_int
// never converts an out-of-range double. And tools/json_constraint.h's whitespace and maxItems bounds (#132).
#include "../src/json.h"
#include "../tools/json_constraint.h"
#include <chrono>
#include <random>
#include <cstdio>
#include <string>

static int fails = 0;
static void check(const char* name, bool ok) {
  printf("%s %s\n", ok ? "ok  " : "FAIL", name);
  fails += !ok;
}
static bool parses(const std::string& s) {
  Json j;
  return Json::try_parse(s, j);
}

int main() {
  check("number", parses("1.5") && parses("-2e3") && parses("[0, 1, 2]"));
  check("1.0.0 refused", !parses("1.0.0"));
  check("1e refused", !parses("1e"));
  check("-- refused", !parses("--1"));
  check("1e999 refused (not finite)", !parses("1e999"));
  check("\\u0041 = A", [] { Json j; return Json::try_parse("\"\\u0041\"", j) && j.as_string() == "A"; }());
  check("\\u12 refused", !parses("\"\\u12\""));
  check("\\uZZZZ refused", !parses("\"\\uZZZZ\""));
  {
    Json j;
    const bool ok = Json::try_parse(R"({"a": 1, "b": 2, "a": 3})", j);
    check("repeated key: last wins, one entry", ok && j["a"].as_int() == 3 && j.size() == 2 && j.dump() == R"({"a":3,"b":2})");
  }
  {
    std::string big = "{";
    for (int i = 0; i < 200000; ++i) big += (i ? ",\"k" : "\"k") + std::to_string(i % 1000) + "\":" + std::to_string(i);
    big += "}";
    const auto t0 = std::chrono::steady_clock::now();
    Json j;
    const bool ok = Json::try_parse(big, j);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check("200,000 keys (1,000 distinct) in under 2 s", ok && j.size() == 1000 && j["k5"].as_int() == 199005 && ms < 2000);
  }
  {
    Json o = Json::object();
    o.set("x", Json(std::nan("")));
    o.set("y", Json(1e300));
    check("nan serializes as null", o.dump().find("\"x\":null") != std::string::npos);
    check("as_int of 1e300 is the default", o["y"].as_int(-7) == -7);
  }
  {
    // (#132: pretty-printed JSON with 2-space indents at depths 4 and 5, objects free-form at the bottom, strict
    //  json_schema and json_object; every prefix of the text must stay open, the whole text DONE)
    Json sc;
    Json::try_parse(R"({"type":"object","required":["a"],"properties":{"a":{"type":"object","properties":{"b":{
      "type":"object","properties":{"c":{"type":"object","properties":{"d":{"type":"object",
      "additionalProperties":true},"e":{"type":"array","items":{"type":"object"}}}}}}}}}})", sc);
    const std::string text =
        "{\n  \"a\": {\n    \"b\": {\n      \"c\": {\n        \"d\": {\n          \"k1\": \"v\",\n          \"k2\": 1\n"
        "        },\n        \"e\": [\n          {\n            \"x\": true\n          }\n        ]\n      }\n    }\n  }\n}";
    for (int mode = 0; mode < 2; ++mode) {
      jcon::Checker c(mode ? Json::object() : sc, mode == 1);
      bool open = true;
      for (size_t n = 1; n < text.size() && open; ++n) open = c.check(text.substr(0, n)) == jcon::PARTIAL;
      check(mode ? "#132 json_object, depth 5 indents: every prefix open" : "#132 schema, depth 5 indents: every prefix open", open);
      check(mode ? "#132 json_object, depth 5 indents: done" : "#132 schema, depth 5 indents: done", c.check(text) == jcon::DONE);
    }
    jcon::Checker any(Json::object(), false);
    check("whitespace: 32 spaces on a line open", any.check("{" + std::string(32, ' ')) == jcon::PARTIAL);
    check("whitespace: 33 spaces refused", any.check("{" + std::string(33, ' ')) == jcon::FAIL);
    check("whitespace: 2 line breaks open, \\r\\n one", any.check("{\r\n\n" + std::string(20, ' ')) == jcon::PARTIAL);
    check("whitespace: 3 line breaks refused", any.check("{\n\n\n") == jcon::FAIL);
    check("whitespace: padding bounded (2 lines of 32 spaces, then more refused)",
          any.check("{" + std::string(32, ' ') + "\n" + std::string(32, '\t') + "\n" + std::string(33, ' ')) == jcon::FAIL);
  }
  {
    // (#132: maxItems reached, only ']' may follow: the comma used to be taken and the answer ended "...},")
    Json sc;
    Json::try_parse(R"({"type":"array","maxItems":2,"items":{"type":"object"}})", sc);
    jcon::Checker c(sc, false);
    check("maxItems 2: a third comma refused", c.check("[{}, {},") == jcon::FAIL);
    check("maxItems 2: ']' after two", c.check("[{}, {}]") == jcon::DONE);
    check("maxItems 2: open after two", c.check("[{}, {} ") == jcon::PARTIAL);
    check("maxItems 2: a second comma taken", c.check("[{}, ") == jcon::PARTIAL);
    Json z;
    Json::try_parse(R"({"type":"array","maxItems":0})", z);
    jcon::Checker c0(z, false);
    check("maxItems 0: only []", c0.check("[]") == jcon::DONE && c0.check("[1") == jcon::FAIL);
  }
  {
    // (the sweep of 2026-12-24: enum numbers that start alike, $refs, a chain of two-branch $refs)
    auto mk = [](const std::string& t) { Json j; Json::try_parse(t, j); return j; };
    auto res = [&](const std::string& sc, const std::string& s) { return jcon::Checker(mk(sc), false).check(s); };
    const std::string en = R"({"type":"object","properties":{"n":{"enum":[1,2,10,11,12,null]}},"required":["n"]})";
    check("enum numbers: 12 after 1", res(en, "{\"n\":12}") == jcon::DONE && res(en, "{\"n\":1}") == jcon::DONE);
    check("enum numbers: 1 open, 13 and 122 refused", res(en, "{\"n\":1") == jcon::PARTIAL &&
          res(en, "{\"n\":13") == jcon::FAIL && res(en, "{\"n\":122") == jcon::FAIL);
    check("enum: null beside numbers", res(en, "{\"n\":null}") == jcon::DONE);
    const std::string rf = R"({"$defs":{"a/b":{"type":"integer"}},"type":"object","properties":{
      "x":{"$ref":"#/$defs/a~1b"},"y":{"$ref":"#/properties/x"},"z":{"$ref":"#/$defs/none"}}})";
    check("$ref: an escaped name", res(rf, "{\"x\":5}") == jcon::DONE && res(rf, "{\"x\":\"a") == jcon::FAIL);
    check("$ref: to a property", res(rf, "{\"y\":5}") == jcon::DONE && res(rf, "{\"y\":\"a") == jcon::FAIL);
    check("$ref: to nothing, any value (not the root's)", res(rf, "{\"z\":\"a\"}") == jcon::DONE);
    const char* self = R"({"type":"object","properties":{"c":{"$ref":"#"}},"additionalProperties":false})";
    check("$ref: # is the root", res(self, "{\"c\":{\"c\":{}}}") == jcon::DONE &&
          res(self, "{\"c\":{\"d") == jcon::FAIL);
    std::string chain = R"({"$defs":{)";
    for (int k = 0; k < 28; ++k)
      chain += "\"d" + std::to_string(k) + "\":{\"anyOf\":[{\"$ref\":\"#/$defs/d" + std::to_string(k + 1) +
               "\"},{\"$ref\":\"#/$defs/d" + std::to_string(k + 1) + "\"}]},";
    chain += R"("d28":{"type":"integer"}},"$ref":"#/$defs/d0"})";
    const auto t0 = std::chrono::steady_clock::now();
    const jcon::Res rc = res(chain, "\"a");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check("a chain of 28 two-branch $refs in under 1 s", rc == jcon::FAIL && ms < 1000);
  }
  {
    // (#144: minLength / maxLength in code points of the decoded string, pattern as an anchored prefix match, and the
    //  400 for a keyword the output cannot be held to)
    auto mk = [](const char* t) { Json j; Json::try_parse(t, j); return j; };
    auto res = [&](const char* sc, const std::string& s) { return jcon::Checker(mk(sc), false).check(s); };
    const char* m3 = R"({"type":"string","maxLength":3})";
    check("maxLength 3: \"abc\" done", res(m3, "\"abc\"") == jcon::DONE);
    check("maxLength 3: \"abc open", res(m3, "\"abc") == jcon::PARTIAL);
    check("maxLength 3: \"abcd refused", res(m3, "\"abcd") == jcon::FAIL);
    const char* m2 = R"({"type":"string","maxLength":2})";
    check("maxLength 2: two 2-byte chars done", res(m2, "\"\xC3\xA9\xC3\xA9\"") == jcon::DONE);
    check("maxLength 2: a third 2-byte char refused", res(m2, "\"\xC3\xA9\xC3\xA9x") == jcon::FAIL);
    check("maxLength 2: a 4-byte char counts one", res(m2, "\"\xF0\x9F\x98\x80" "a\"") == jcon::DONE);
    check("maxLength 2: a char's first byte open below the bound", res(m2, "\"\xC3\xA9\xC3") == jcon::PARTIAL);
    check("maxLength 2: a char's first byte refused at the bound", res(m2, "\"\xC3\xA9\xC3\xA9\xC3") == jcon::FAIL);
    check("maxLength 2: \\n counts one", res(m2, "\"\\n\\t\"") == jcon::DONE);
    check("maxLength 2: an escape begun below the bound open", res(m2, "\"\\n\\") == jcon::PARTIAL);
    check("maxLength 2: an escape begun at the bound refused", res(m2, "\"\\n\\t\\") == jcon::FAIL);
    check("maxLength 2: \\u00e9 counts one", res(m2, "\"\\u00e9\\u00e9\"") == jcon::DONE);
    const char* m1 = R"({"type":"string","maxLength":1})";
    check("maxLength 1: a surrogate pair counts one", res(m1, "\"\\ud83d\\ude00\"") == jcon::DONE);
    check("maxLength 1: half a surrogate pair open", res(m1, "\"\\ud83d\\ude") == jcon::PARTIAL);
    const char* m0 = R"({"type":"string","maxLength":0})";
    check("maxLength 0: only \"\"", res(m0, "\"\"") == jcon::DONE && res(m0, "\"a") == jcon::FAIL &&
                                         res(m0, "\"\\") == jcon::FAIL);
    const char* n2 = R"({"type":"string","minLength":2})";
    check("minLength 2: \"\" and \"a\" refused", res(n2, "\"\"") == jcon::FAIL && res(n2, "\"a\"") == jcon::FAIL);
    check("minLength 2: \"a open, \"ab\" done", res(n2, "\"a") == jcon::PARTIAL && res(n2, "\"ab\"") == jcon::DONE);
    check("minLength 2: one 4-byte char is one", res(n2, "\"\xF0\x9F\x98\x80\"") == jcon::FAIL);
    check("minLength 1 maxLength 1", res(R"({"type":"string","minLength":1,"maxLength":1})", "\"x\"") == jcon::DONE &&
                                     res(R"({"type":"string","minLength":1,"maxLength":1})", "\"\"") == jcon::FAIL);

    const char* p1 = R"({"type":"string","pattern":"^[a-z]+_[0-9]{2}$"})";
    check("pattern: ab_12 done", res(p1, "\"ab_12\"") == jcon::DONE);
    check("pattern: ab_1 open, ab_1 closed refused", res(p1, "\"ab_1") == jcon::PARTIAL && res(p1, "\"ab_1\"") == jcon::FAIL);
    check("pattern: a dead prefix refused (ab-)", res(p1, "\"ab-") == jcon::FAIL);
    check("pattern: past the end refused (ab_123)", res(p1, "\"ab_123") == jcon::FAIL);
    check("pattern: \"\" closed refused", res(p1, "\"\"") == jcon::FAIL);
    const char* pu = R"({"type":"string","pattern":"abc"})";
    check("pattern unanchored: found inside", res(pu, "\"xxabcyy\"") == jcon::DONE);
    check("pattern unanchored: absent, closed refused", res(pu, "\"xxab\"") == jcon::FAIL && res(pu, "\"xxab") == jcon::PARTIAL);
    // (the #144 owner's pattern: actor_0003 got through)
    const char* po = R"({"type":"string","pattern":"^(?:record_[0-9]{1,4}|direct_current_turn)$"})";
    check("#144 pattern: both branches", res(po, "\"record_0003\"") == jcon::DONE && res(po, "\"direct_current_turn\"") == jcon::DONE);
    check("#144 pattern: actor_0003 refused at its a", res(po, "\"a") == jcon::FAIL);
    check("#144 pattern: dead prefixes", res(po, "\"direct_x") == jcon::FAIL && res(po, "\"rec0") == jcon::FAIL &&
                                          res(po, "\"record_\"") == jcon::FAIL && res(po, "\"record_12345") == jcon::FAIL);
    // (the #144 server run: after "direct_" the 4B spelled current_turn in overlong 2-byte forms, 0xC1 0xA3 for 'c')
    bool bytes_ok = true;
    for (const char* b : {"\xE4", "\xE4\xB8", "\x80", "\xBF\xBF", "\xF0\x9F", "\xF0\x9F\x98", "\xC3", "\xC1", "\xC1\xA3",
                          "\xC0", "\xE0", "\xE0\x81", "\xF0", "\xF0\x80"})
      bytes_ok = bytes_ok && res(po, std::string("\"direct_") + b) == jcon::FAIL;
    check("#144 pattern: no byte or overlong form can become the next letter", bytes_ok);
    const char* s0 = R"({"type":"string"})";
    check("UTF-8: overlong, surrogate, above U+10FFFF and stray bytes refused in any string",
          res(s0, "\"\xC1\xA3") == jcon::FAIL && res(s0, "\"\xC0\x80") == jcon::FAIL && res(s0, "\"\xE0\x80\x80") == jcon::FAIL &&
          res(s0, "\"\xED\xA0\x80") == jcon::FAIL && res(s0, "\"\xF4\x90\x80\x80") == jcon::FAIL && res(s0, "\"\xF5") == jcon::FAIL &&
          res(s0, "\"\x80") == jcon::FAIL && res(s0, "\"\xC3\x28") == jcon::FAIL);
    check("UTF-8: valid sequences and their unfinished starts open",
          res(s0, "\"\xC3\xA9\xE4\xB8\x80\xF0\x9F\x98\x80\xEF\xBF\xBD\"") == jcon::DONE && res(s0, "\"\xF4\x8F\xBF") == jcon::PARTIAL &&
          res(s0, "\"\xE0\xA0") == jcon::PARTIAL && res(s0, "\"\xED\x9F") == jcon::PARTIAL);
    // (the #144 owner's prose bound: a runaway string must close at 4,000 characters)
    const char* p4 = R"({"type":"object","required":["prose"],"properties":{"prose":{"type":"string","maxLength":4000}}})";
    check("#144 maxLength 4000: open at 4,000, refused at 4,001, closes",
          res(p4, "{\"prose\": \"" + std::string(4000, 'x')) == jcon::PARTIAL &&
          res(p4, "{\"prose\": \"" + std::string(4001, 'x')) == jcon::FAIL &&
          res(p4, "{\"prose\": \"" + std::string(4000, 'x') + "\"}") == jcon::DONE);
    const char* pd = R"({"type":"string","pattern":"^\\d{3}-\\w+\\.txt$"})";
    check("pattern escapes \\d \\w \\.", res(pd, "\"123-ab_c.txt\"") == jcon::DONE && res(pd, "\"123-abXtxt\"") == jcon::FAIL);
    const char* pc = R"({"type":"string","pattern":"^[^0-9\\s]{2,3}$"})";
    check("pattern negated class {2,3}", res(pc, "\"ab\"") == jcon::DONE && res(pc, "\"a1") == jcon::FAIL &&
                                         res(pc, "\"abcd") == jcon::FAIL && res(pc, "\"a\"") == jcon::FAIL);
    const char* pdot = R"({"type":"string","pattern":"^.{2}$"})";
    check("pattern . takes a multi-byte char as one", res(pdot, "\"\xC3\xA9\xF0\x9F\x98\x80\"") == jcon::DONE &&
                                                       res(pdot, "\"\xC3\xA9\xC3\xA9\xC3") == jcon::FAIL);
    const char* pq = R"({"type":"string","pattern":"^a\"b?$"})";
    check("pattern: an escaped quote in the text", res(pq, "\"a\\\"\"") == jcon::DONE && res(pq, "\"a\\\"b\"") == jcon::DONE &&
                                                    res(pq, "\"a\\n") == jcon::FAIL);
    const char* pm = R"({"type":"string","pattern":"^a+b$","maxLength":3})";
    check("pattern + maxLength: room kept for the end", res(pm, "\"aa") == jcon::PARTIAL && res(pm, "\"aaa") == jcon::FAIL &&
                                                         res(pm, "\"aab\"") == jcon::DONE);
    check("pattern + maxLength: no value fits, refused at once",
          res(R"({"type":"string","pattern":"^a{5}$","maxLength":3})", "\"") == jcon::FAIL);
    check("pattern optional ? * and {m,}", res(R"({"type":"string","pattern":"^ab?c*d{2,}$"})", "\"acccddd\"") == jcon::DONE &&
                                            res(R"({"type":"string","pattern":"^ab?c*d{2,}$"})", "\"abbd") == jcon::FAIL);

    const char* arr = R"({"type":"array","items":{"type":"string","maxLength":2}})";
    check("nested: array items' maxLength", res(arr, "[\"ab\", \"a") == jcon::PARTIAL && res(arr, "[\"ab\", \"abc") == jcon::FAIL);
    const char* any = R"({"anyOf":[{"type":"string","maxLength":1},{"type":"integer"}]})";
    printf("     (anyOf: %d %d %d)\n", res(any, "\"a\""), res(any, "\"ab"), res(any, "12"));
    check("nested: anyOf", res(any, "\"a\"") == jcon::DONE && res(any, "\"ab") == jcon::FAIL && res(any, "12") != jcon::FAIL);
    const char* ref = R"({"$defs":{"s":{"type":"string","pattern":"^x+$"}},"type":"object","required":["k"],
                          "properties":{"k":{"$ref":"#/$defs/s"}}})";
    check("nested: $ref pattern", res(ref, "{\"k\": \"xx\"}") == jcon::DONE && res(ref, "{\"k\": \"xy") == jcon::FAIL);

    auto why = [&](const char* sc) { return jcon::unsupported(mk(sc)); };
    auto has = [](const std::string& s, const char* a, const char* b) {
      return s.find(a) != std::string::npos && s.find(b) != std::string::npos;
    };
    check("400: annotations accepted",
          why(R"({"title":"t","description":"d","type":"object","properties":{"a":{"type":"string","examples":["x"],
                 "default":"y","maxLength":4}},"$schema":"x"})").empty());
    std::string w = why(R"({"type":"object","properties":{"when":{"type":"string","format":"uri"}}})");
    printf("     (%s)\n", w.c_str());
    check("400: format named with its path", has(w, "\"format\"", "when"));
    w = why(R"({"type":"string","pattern":"^(?=a)b$"})");
    printf("     (%s)\n", w.c_str());
    check("400: a lookahead refused", has(w, "pattern", "look"));
    w = why(R"({"type":"string","pattern":"^(a)\\1$"})");
    printf("     (%s)\n", w.c_str());
    check("400: a backreference refused", has(w, "pattern", "backreference"));
    w = why(R"({"type":"string","pattern":"^a+$","minLength":2})");
    printf("     (%s)\n", w.c_str());
    check("400: pattern with minLength refused", has(w, "pattern", "minLength"));
    w = why(R"({"type":"array","items":{"anyOf":[{"type":"string"},{"type":"string","maxLength":-1}]}})");
    printf("     (%s)\n", w.c_str());
    check("400: a negative maxLength refused with its path", has(w, "maxLength", "anyOf"));
    w = why(R"({"type":"object","properties":{"a":{"$ref":"#/$defs/nope"}}})");
    printf("     (%s)\n", w.c_str());
    check("400: a $ref to nothing refused", has(w, "$ref", "nope"));
    w = why(R"({"type":"object","patternProperties":{"^x":{"type":"string"}}})");
    check("400: patternProperties refused", has(w, "patternProperties", "#"));
    check("400: maxLength / minLength / pattern / $defs accepted",
          why(R"({"$defs":{"s":{"type":"string","pattern":"^x+$","maxLength":9}},"type":"array",
                 "items":{"anyOf":[{"$ref":"#/$defs/s"},{"type":"string","minLength":1,"maxLength":4}]}})").empty());

    // (the subset joined after the user's parity rule: what llama.cpp enforces, we enforce)
    const char* ib = R"({"type":"integer","minimum":10,"maximum":250})";
    check("integer 10..250: 10, 99, 250 done", res(ib, "10 ") == jcon::DONE && res(ib, "99 ") == jcon::DONE && res(ib, "250 ") == jcon::DONE);
    check("integer 10..250: 9 and 251 refused", res(ib, "9 ") == jcon::FAIL && res(ib, "251 ") == jcon::FAIL);
    check("integer 10..250: 2 open (20-29, 200-250), 26 open, 260 refused",
          res(ib, "2") == jcon::PARTIAL && res(ib, "26") == jcon::PARTIAL && res(ib, "260") == jcon::FAIL);
    check("integer 10..250: 3 open (30-39), 30 open, 300 refused", res(ib, "3") == jcon::PARTIAL && res(ib, "300") == jcon::FAIL);
    check("integer 10..250: - and 0 refused", res(ib, "-") == jcon::FAIL && res(ib, "0") == jcon::FAIL);
    const char* ie = R"({"type":"integer","exclusiveMinimum":-5,"exclusiveMaximum":0})";
    check("integer (-5, 0) exclusive: -4..-1 only", res(ie, "-4 ") == jcon::DONE && res(ie, "-1 ") == jcon::DONE &&
                                                     res(ie, "-5 ") == jcon::FAIL && res(ie, "0") == jcon::FAIL &&
                                                     res(ie, "-") == jcon::PARTIAL && res(ie, "-0") == jcon::FAIL && res(ie, "-12") == jcon::FAIL);
    const char* ia = R"({"type":"integer","minimum":-3})";
    check("integer >= -3: -3 done, -4 refused, -10 refused at -1's next digit",
          res(ia, "-3 ") == jcon::DONE && res(ia, "-4 ") == jcon::FAIL && res(ia, "-1") == jcon::PARTIAL && res(ia, "-10") == jcon::FAIL &&
          res(ia, "123456789012 ") == jcon::DONE);
    check("integer bounds at int64's ends", res(R"({"type":"integer","maximum":9223372036854775807})", "9223372036854775807 ") == jcon::DONE &&
                                             res(R"({"type":"integer","minimum":-9223372036854775808})", "-9223372036854775808 ") == jcon::DONE);
    check("integer bounds in a property", res(R"({"type":"object","properties":{"n":{"type":"integer","minimum":1,"maximum":5}}})",
                                              "{\"n\": 6") == jcon::FAIL);
    w = why(R"({"type":"number","minimum":0})");
    printf("     (%s)\n", w.c_str());
    check("400: minimum on a number", has(w, "minimum", "integer"));
    w = why(R"({"type":"integer","minimum":5,"maximum":4})");
    check("400: integer bounds nothing meets", has(w, "no integer", "#"));
    check("400: integer bounds accepted", why(R"({"type":"integer","minimum":0,"exclusiveMaximum":10})").empty());

    const char* ao = R"({"allOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},
                                   {"properties":{"b":{"type":"string","maxLength":2}},"required":["b"]}]})";
    check("allOf objects merged: both keys taken", res(ao, "{\"a\": 1, \"b\": \"xy\"}") == jcon::DONE);
    check("allOf objects merged: b's bound kept, a required", res(ao, "{\"a\": 1, \"b\": \"xyz") == jcon::FAIL &&
                                                                 res(ao, "{\"b\": \"x\"}") == jcon::FAIL);
    check("allOf objects merged: other keys refused", res(ao, "{\"c\"") == jcon::FAIL);
    const char* ar = R"({"$defs":{"base":{"type":"object","properties":{"id":{"type":"string","pattern":"^u[0-9]+$"}},"required":["id"]}},
                         "allOf":[{"$ref":"#/$defs/base"},{"properties":{"n":{"type":"integer"}}}]})";
    check("allOf with $ref merged", res(ar, "{\"id\": \"u12\", \"n\": 3}") == jcon::DONE && res(ar, "{\"id\": \"x") == jcon::FAIL);
    const char* as = R"({"allOf":[{"type":"string","maxLength":3},{"type":"string","pattern":"^a"}]})";
    check("allOf strings: every one kept", res(as, "\"abc\"") == jcon::DONE && res(as, "\"b") == jcon::FAIL &&
                                           res(as, "\"abcd") == jcon::FAIL);
    check("allOf integers: bounds joined", res(R"({"allOf":[{"type":"integer","minimum":3},{"type":"integer","maximum":5}]})", "6 ") == jcon::FAIL &&
                                           res(R"({"allOf":[{"type":"integer","minimum":3},{"type":"integer","maximum":5}]})", "4 ") == jcon::DONE);

    const char* pi = R"({"type":"array","prefixItems":[{"type":"integer"},{"type":"string","maxLength":1}],"items":false})";
    check("prefixItems: each its own schema", res(pi, "[1, \"a\"]") == jcon::DONE && res(pi, "[\"a\"") == jcon::FAIL &&
                                              res(pi, "[1, 2") == jcon::FAIL && res(pi, "[1, \"ab") == jcon::FAIL);
    check("prefixItems with items false: no third", res(pi, "[1, \"a\",") == jcon::FAIL && res(pi, "[1]") == jcon::DONE);
    const char* pr = R"({"type":"array","prefixItems":[{"type":"string"}],"items":{"type":"integer"},"minItems":2})";
    check("prefixItems then items", res(pr, "[\"x\", 1, 2]") == jcon::DONE && res(pr, "[\"x\", \"y") == jcon::FAIL &&
                                    res(pr, "[\"x\"]") == jcon::FAIL);
    check("400: prefixItems and items false accepted", why(pi).empty());

    const char* fd = R"({"type":"string","format":"date"})";
    check("format date", res(fd, "\"2026-12-08\"") == jcon::DONE && res(fd, "\"2026-13") == jcon::FAIL &&
                         res(fd, "\"2026-02-32") == jcon::FAIL && res(fd, "\"26-") == jcon::FAIL && res(fd, "\"2026-1") == jcon::PARTIAL);
    const char* ft = R"({"type":"string","format":"time"})";
    check("format time (llama's: seconds and a zone required)", res(ft, "\"23:59:07Z\"") == jcon::DONE &&
          res(ft, "\"08:00:00.123+07:00\"") == jcon::DONE && res(ft, "\"24") == jcon::FAIL && res(ft, "\"10:00\"") == jcon::FAIL &&
          res(ft, "\"10:00:00\"") == jcon::FAIL);
    const char* fdt = R"({"type":"string","format":"date-time"})";
    check("format date-time", res(fdt, "\"2026-12-08T16:58:31Z\"") == jcon::DONE && res(fdt, "\"2026-12-08 ") == jcon::FAIL);
    const char* fu = R"({"type":"string","format":"uuid"})";
    check("format uuid", res(fu, "\"123e4567-e89b-12d3-A456-426614174000\"") == jcon::DONE && res(fu, "\"123g") == jcon::FAIL &&
                         res(fu, "\"123e4567e") == jcon::FAIL);
    check("format with maxLength below its size: refused at once",
          res(R"({"type":"string","format":"date","maxLength":5})", "\"") == jcon::FAIL);
    w = why(R"({"type":"string","format":"date","pattern":"^2"})");
    check("400: format with pattern", has(w, "format", "pattern"));
    std::vector<std::string> all;
    jcon::unsupported(mk(R"({"type":"object","properties":{"u":{"type":"string","format":"uri"},"n":{"type":"number","maximum":3},
                            "x":{"uniqueItems":true}}})"), &all);
    for (const auto& m : all) printf("     (all: %s)\n", m.c_str());
    check("tool schemas: every skipped keyword listed", all.size() == 3);

    // (the review of #144: anchors per top-level branch; keywords beside $ref / anyOf; a pattern's nesting capped)
    const char* an = R"({"type":"string","pattern":"^a|b$"})";
    check("review: ^a|b$ is starts-with-a or ends-with-b", res(an, "\"ax\"") == jcon::DONE && res(an, "\"ax") == jcon::PARTIAL &&
          res(an, "\"xb\"") == jcon::DONE && res(an, "\"xa\"") == jcon::FAIL);
    check("review: ^abc|def takes xdef", res(R"({"type":"string","pattern":"^abc|def"})", "\"xdef\"") == jcon::DONE &&
                                         res(R"({"type":"string","pattern":"^abc|def"})", "\"abcz\"") == jcon::DONE);
    check("review: (^a|^b)c and a^b refused", !why(R"({"type":"string","pattern":"(^a)b"})").empty() &&
                                               !why(R"({"type":"string","pattern":"a^b"})").empty() &&
                                               why(R"({"type":"string","pattern":"^a$|^b$"})").empty());
    const char* sr = R"({"$defs":{"s":{"type":"string"}},"$ref":"#/$defs/s","maxLength":2})";
    check("review: maxLength beside $ref enforced", res(sr, "\"abcdef\"") == jcon::FAIL && res(sr, "\"abc") == jcon::FAIL &&
                                                    res(sr, "\"ab\"") == jcon::DONE && res(sr, "12") == jcon::FAIL && why(sr).empty());
    const char* sa = R"({"type":"string","maxLength":2,"anyOf":[{"pattern":"a"},{"pattern":"b"}]})";
    check("review: maxLength beside anyOf enforced", res(sa, "\"aaaaa\"") == jcon::FAIL && res(sa, "\"aaa") == jcon::FAIL &&
                                                     res(sa, "\"ab\"") == jcon::DONE && res(sa, "\"cc\"") == jcon::FAIL);
    const char* sd = R"({"$defs":{"o":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}},
                         "type":"object","properties":{"k":{"$ref":"#/$defs/o","description":"d"}}})";
    check("review: a description beside $ref changes nothing", res(sd, "{\"k\": {\"a\": 1}}") == jcon::DONE &&
                                                               res(sd, "{\"k\": {\"b\"") == jcon::FAIL);
    {
      std::string p(2000, '(');
      p += "a" + std::string(2000, ')');
      jre::Nfa nf;
      const std::string e = jre::Compiler::compile(p, nf);
      printf("     (2,000 nested groups: %s)\n", e.c_str());
      check("review: 2,000 nested groups refused, no crash", e.find("64") != std::string::npos);
      std::string q(64, '(');
      q += "a" + std::string(64, ')');
      check("review: 64 nested groups taken", jre::Compiler::compile(q, nf).empty());
      check("review: a pattern over 4,096 bytes refused", !jre::Compiler::compile(std::string(5000, 'a'), nf).empty());
      check("review: a** refused", !jre::Compiler::compile("a**", nf).empty() && jre::Compiler::compile("a*?", nf).empty());
    }

    // (the cost: a 4,000-code-point bound and a pattern, every prefix of a 3,000-char answer checked once)
    std::string text = "{\"p\": \"";
    while (text.size() < 3000) text += "lorem ipsum, dolor sit amet. ";
    for (const char* pl : {R"({"type":"object","properties":{"p":{"type":"string"}}})",
                           R"({"type":"object","properties":{"p":{"type":"string","maxLength":4000}}})",
                           R"({"type":"object","properties":{"p":{"type":"string","maxLength":4000,"pattern":"^[A-Za-z ,.]+$"}}})"}) {
      jcon::Checker cl(mk(pl), false);
      const auto t0 = std::chrono::steady_clock::now();
      bool open = true;
      // (as the sampler does: the answer so far as the prefix, then a check of it one token longer)
      for (size_t n = 1; n <= text.size() && open; ++n) {
        cl.set_prefix(text.substr(0, n - 1));
        open = cl.check(text.substr(0, n)) == jcon::PARTIAL;
      }
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      printf("     (3,000 prefixes, %s: %.1f ms, %.2f us a check)\n", pl + 52, ms, ms * 1000 / text.size());
      check("long string: every prefix open", open);
    }
  }
  // #145: free_string_after() + plain_piece(): wherever it says the text ends in a free string, every plain piece must
  // be one the full check keeps (not FAIL), with and without set_prefix's memo; strings under maxLength / pattern /
  // allOf / enum / format and object keys never count as free; random pieces as well as the edge cases
  {
    const char* schemas[][2] = {
        {R"({"type":"object","properties":{"narration":{"type":"string"},"mood":{"enum":["a","b"]},"n":{"type":"integer"}},"required":["narration"]})",
         "{\"narration\": \"H\xC3\xA9 said \\\"hi\\\" \\u00e9 ok \\ud83d\\ude00!\", \"mood\": \"a\", \"n\": 3}"},
        {R"({"type":"array","items":{"type":"string"}})", "[\"ab\", \"c\\nd\", \"\xC3\xA9\xE6\x97\xA5\"]"},
        {R"({"anyOf":[{"type":"string","maxLength":5},{"type":"string"}]})", "\"abcdefgh\""},
        {R"({"type":"string","pattern":"^[a-z]+$"})", "\"abc\""},
        {R"({"allOf":[{"type":"string"},{"maxLength":3}]})", "\"ab\""},
        {R"({"type":"object","properties":{"s":{"type":"string","maxLength":4},"t":{"type":"string"}}})", "{\"s\": \"abcd\", \"t\": \"xyz\"}"},
        {R"({})", "{\"a\": [\"x\", {\"b\": \"yy\"}], \"c\": \"zz\"}"},
        {R"({"type":"object","properties":{"k":{"anyOf":[{"type":"integer"},{"type":"string"}]}}})", "{\"k\": \"abc\"}"},
        {R"({"type":"string","format":"date"})", "\"2026-12-08\""},
        {R"({"type":"object","properties":{"e":{"type":"string","enum":["xy","xz"]},"f":{"type":"string","minLength":2}}})", "{\"e\": \"xy\", \"f\": \"abc\"}"},
    };
    std::vector<std::string> pieces = {" a", "abc", "\xC3\xA9", "\xC3", "\"", "\\", "x\"", "\n", "\xE6\x97\xA5\xE6\x9C\xAC",
                                       "\xF0\x9F\x98\x80", "}", ",", " ", "\x7F", "a\\n", "\xE2\x82", "\xED\xA0\x80",
                                       "\xC0\xAF", "\t", "\"}", "123", "-", "\xE2\x82\xAC", "\xF4\x90\x80\x80"};
    std::mt19937_64 g(145);
    for (int k = 0; k < 400; ++k) {  // (random pieces: ASCII, UTF-8 characters, stray bytes)
      std::string p;
      const int n = 1 + (int)(g() % 6);
      for (int j = 0; j < n; ++j) {
        const int kind = (int)(g() % 10);
        if (kind < 6) p += (char)(0x20 + g() % 0x60);
        else if (kind == 6) p += "\xC3\xB6";
        else if (kind == 7) p += "\xE2\x80\x94";
        else if (kind == 8) p += (char)(0x80 + g() % 0x80);
        else p += (char)(g() % 0x20);
      }
      pieces.push_back(p);
    }
    int states = 0, free_states = 0, checks = 0, wrong = 0, tails = 0, tail_wrong = 0, free_by_schema[16] = {};
    for (int si = 0; si < (int)(sizeof schemas / sizeof schemas[0]); ++si) {
      Json sc;
      Json::try_parse(schemas[si][0], sc);
      const std::string text = schemas[si][1];
      for (int memo = 0; memo < 2; ++memo) {
        jcon::Checker c(sc, false);
        for (size_t n = 0; n <= text.size(); ++n) {
          const std::string pre = text.substr(0, n);
          if (memo) c.set_prefix(pre);
          ++states;
          if (!c.free_string_after(pre)) continue;
          ++free_states;
          ++free_by_schema[si];
          for (const std::string& p : pieces) {
            const size_t k = jcon::Checker::plain_prefix(p);
            if (k > 0 && k < p.size()) {  // (a plain start, then the rest: the same verdict as the rest alone)
              ++tails;
              const bool a = c.check(pre + p) != jcon::FAIL, b = c.check(pre + p.substr(k)) != jcon::FAIL;
              if (a != b) {
                ++tail_wrong;
                if (tail_wrong <= 5) printf("     tail verdict differs: schema %d, text [%s], piece [%s]\n", si, pre.c_str(), p.c_str());
              }
            }
            if (!jcon::Checker::plain_piece(p)) continue;
            ++checks;
            if (c.check(pre + p) == jcon::FAIL) {
              ++wrong;
              if (wrong <= 5) printf("     free state wrong: schema %d, text [%s], piece [%s]\n", si, pre.c_str(), p.c_str());
            }
          }
        }
      }
    }
    char what[200];
    snprintf(what, sizeof what, "free strings: every plain piece kept (%d states, %d free, %d pieces checked, %d wrong)",
             states, free_states, checks, wrong);
    check(what, wrong == 0 && free_states > 0);
    snprintf(what, sizeof what, "free strings: a piece's verdict is its rest's after the plain start (%d pieces, %d differ)",
             tails, tail_wrong);
    check(what, tail_wrong == 0 && tails > 0);
    check("free strings: none under pattern, allOf + maxLength or format",
          free_by_schema[3] == 0 && free_by_schema[4] == 0 && free_by_schema[8] == 0);
    check("free strings: found in objects, arrays, {} and an anyOf branch",
          free_by_schema[0] > 0 && free_by_schema[1] > 0 && free_by_schema[2] > 0 && free_by_schema[6] > 0 &&
              free_by_schema[7] > 0);
    check("plain_piece: quotes, backslashes, control bytes, cut or invalid UTF-8 refused",
          !jcon::Checker::plain_piece("\"") && !jcon::Checker::plain_piece("\\") && !jcon::Checker::plain_piece("\n") &&
              !jcon::Checker::plain_piece("\xC3") && !jcon::Checker::plain_piece("\xED\xA0\x80") &&
              !jcon::Checker::plain_piece("\xC0\xAF") && !jcon::Checker::plain_piece("") &&
              jcon::Checker::plain_piece("\xE6\x97\xA5 ok") && jcon::Checker::plain_piece("\x7F"));

    // #145, 2026-12-10: free_room_after(): wherever it gives a room (a string under minLength / maxLength alone), every
    // plain piece of that many code points or fewer is kept by the full check, with and without the memo; a string
    // under maxLength alone refuses a piece one code point longer (the room is exact); free_string_after() stays
    // false there (the tail rule is not used on a bounded string)
    const char* bounded[][2] = {
        {R"({"type":"string","minLength":3,"maxLength":5})", "\"ab\xC3\xA9" "d\""},
        {R"({"type":"string","maxLength":3})", "\"\xE6\x97\xA5" "b\""},
        {R"({"type":"string","minLength":2})", "\"abcdef\""},
        {R"({"anyOf":[{"type":"object","properties":{"content":{"type":"string","minLength":1,"maxLength":8}},"required":["content"]},)"
         R"({"type":"object","properties":{"content":{"type":"string","minLength":1,"maxLength":4}},"required":["content"]}]})",
         "{\"content\": \"abc\\nde\xC3\xA9g\"}"},
        {R"({"anyOf":[{"type":"string","maxLength":2},{"type":"string","maxLength":6}]})", "\"abcde\""},
        {R"({"type":"object","properties":{"s":{"type":"string","maxLength":4,"pattern":"^a"}}})", "{\"s\": \"abc\"}"},
    };
    int bstates = 0, broom = 0, bchecks = 0, bwrong = 0, bexact = 0, bexact_wrong = 0, bfree = 0, room_by[8] = {};
    for (int si = 0; si < (int)(sizeof bounded / sizeof bounded[0]); ++si) {
      Json sc;
      Json::try_parse(bounded[si][0], sc);
      const std::string text = bounded[si][1];
      for (int memo = 0; memo < 2; ++memo) {
        jcon::Checker c(sc, false);
        for (size_t n = 0; n <= text.size(); ++n) {
          const std::string pre = text.substr(0, n);
          if (memo) c.set_prefix(pre);
          ++bstates;
          const int64_t room = c.free_room_after(pre);
          if (c.free_string_after(pre)) ++bfree;
          if (room <= 0) continue;
          ++broom;
          ++room_by[si];
          for (const std::string& p : pieces) {
            if (!jcon::Checker::plain_piece(p)) continue;
            const int64_t cps = jcon::count_cps(p);
            const bool kept = c.check(pre + p) != jcon::FAIL;
            if (cps <= room) {
              ++bchecks;
              if (!kept) {
                ++bwrong;
                if (bwrong <= 5) printf("     bounded state wrong: schema %d, text [%s], room %lld, piece [%s]\n", si, pre.c_str(), (long long)room, p.c_str());
              }
            } else if (si <= 1) {  // (one string under maxLength: a longer piece is refused)
              ++bexact;
              if (kept) ++bexact_wrong;
            }
          }
        }
      }
    }
    snprintf(what, sizeof what, "bounded strings: every plain piece within the room kept (%d states, %d with a room, %d pieces, %d wrong)",
             bstates, broom, bchecks, bwrong);
    check(what, bwrong == 0 && broom > 0 && bchecks > 0);
    snprintf(what, sizeof what, "bounded strings: the room is exact under maxLength (%d longer pieces, %d kept)", bexact, bexact_wrong);
    check(what, bexact > 0 && bexact_wrong == 0);
    check("bounded strings: never free_string_after's, no room under a pattern, found in the #145-shaped anyOf",
          bfree == 0 && room_by[5] == 0 && room_by[3] > 0 && room_by[4] > 0 && room_by[2] > 0);
    Json s35;
    Json::try_parse(bounded[0][0], s35);
    jcon::Checker cb(s35, false);
    check("minLength 3 maxLength 5: room 5 / 3 / 0, \"ab\" closed refused, \"abcdef refused",
          cb.free_room_after("\"") == 5 && cb.free_room_after("\"ab") == 3 && cb.free_room_after("\"abcde") == 0 &&
              cb.check("\"ab\"") == jcon::FAIL && cb.check("\"abcdef") == jcon::FAIL && cb.check("\"abcde\"") == jcon::DONE);
  }
  printf(fails ? "test_json: %d failed\n" : "test_json: all passed\n", fails);
  return fails ? 1 : 0;
}
