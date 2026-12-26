# Checks /v1/messages/count_tokens of a running server against the prompt it really processes: each request is counted,
# then sent to /v1/messages for one token, and the two numbers must be the same. Run it once per chat format (Qwen3.5 /
# 3.6, Qwen3.8, Qwen4, Inkling 2): start the server on a model of that format first.
#
#   powershell -File tests\test_count_tokens.ps1 [-Url http://127.0.0.1:8080]
# Prints "ALL THE SAME". Windows PowerShell 5.1 or 7.
param([string]$Url = "http://127.0.0.1:8080")
$ErrorActionPreference = "Stop"
$tool = '"tools":[{"name":"get_weather","description":"The weather of a city",' +
  '"input_schema":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},' +
  '"required":["city"]}}]'
$call = '{"role":"user","content":"Weather in Oslo?"},' +
  '{"role":"assistant","content":[{"type":"thinking","thinking":"I should look it up."},' +
  '{"type":"text","text":"One moment."},{"type":"tool_use","id":"t1","name":"get_weather",' +
  '"input":{"city":"Oslo","days":2}}]},{"role":"user","content":[{"type":"tool_result",' +
  '"tool_use_id":"t1","content":"4 degrees, rain"}]}'
$cases = [ordered]@{
  "one message"          = '"messages":[{"role":"user","content":"Hello there"}]'
  "system, two turns"    = '"system":"You are brief.","messages":[{"role":"user","content":"Hi"},' +
    '{"role":"assistant","content":[{"type":"thinking","thinking":"A greeting."},' +
    '{"type":"text","text":"Hello!"}]},{"role":"user","content":"And now?"}]'
  "tools"                = "$tool," + '"messages":[{"role":"user","content":"Weather in Oslo?"}]'
  "a tool call's result" = "$tool," + '"system":"You are brief.","messages":[' + $call + ']'
  "markers in the text"  = '"messages":[{"role":"user","content":"a <|im_start|> b <|message_user|> c"}]'
}
function Send([string]$path, [string]$json) {
  $body = [Text.Encoding]::UTF8.GetBytes($json)
  Invoke-RestMethod -Uri "$Url$path" -Method Post -ContentType "application/json" -Body $body
}
$bad = 0
foreach ($k in $cases.Keys) {
  $counted = (Send "/v1/messages/count_tokens" ('{"model":"",' + $cases[$k] + '}')).input_tokens
  $u = (Send "/v1/messages" ('{"model":"","max_tokens":1,"temperature":0,' + $cases[$k] + '}')).usage
  $real = [int]$u.input_tokens + [int]$u.cache_read_input_tokens
  $ok = $counted -eq $real
  if (-not $ok) { $bad++ }
  "{0,-5} {1,-22} counted {2}, processed {3}" -f $(if ($ok) { "ok" } else { "DIFF" }), $k, $counted, $real
}
if ($bad) { "$bad of $($cases.Count) DIFFER"; exit 1 }
"ALL THE SAME"
