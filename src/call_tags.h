// The tags of a model's tool calls written as text, one parameter after the other, inside <tool_call> ... </tool_call>:
// what the parsers (src/chat.h parse_tool_calls, partial_tool_calls, calls_at_end, OutputParser) and the constraint
// (tools/tool_constraint.h QwenCall) read. A new model with such calls adds its row, not a parser.
#pragma once

struct CallTags {
  const char* func;        // before the function's name
  char name_end;           // the sign that ends the name
  bool eat_name_end;       // it belongs to the name's tag (else it starts the next tag)
  const char* param;       // before a parameter's name
  const char* param_end;   // after it
  const char* value;       // before the value, after param_end ("": the value follows at once)
  const char* value_end;   // after the value
  const char* func_end;    // after the last parameter
  bool newlines;           // a newline after the value's opening and one before its end are the format's
};

// Qwen 3.x: <function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>
inline constexpr CallTags kQwenTags = {"<function=", '>', true, "<parameter=", ">", "", "</parameter>",
                                       "</function>", true};
// Spark-X: NAME<arg_key>K</arg_key><arg_value>V</arg_value>, up to </tool_call>
inline constexpr CallTags kArgKeyTags = {"", '<', false, "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
                                         "</tool_call>", false};
