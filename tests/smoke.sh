#!/usr/bin/env bash
# Smoke tests for the Mia gateway. Usage: tests/smoke.sh [base-url]
set -uo pipefail
BASE="${1:-http://127.0.0.1:8899}"
APP="$(cd "$(dirname "$0")/.." && pwd)"
PASS=0; FAIL=0
ok()   { PASS=$((PASS+1)); echo "  ok   $1"; }
bad()  { FAIL=$((FAIL+1)); echo "  FAIL $1"; }
check(){ if [ "$2" = "$3" ]; then ok "$1 ($2)"; else bad "$1 (got $2, want $3)"; fi; }

echo "Mia smoke tests @ $BASE"

code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/api/health"); check "health" "$code" 200
curl -s "$BASE/api/health" | grep -q '"medgemma":true' && ok "models loaded" || bad "models loaded"
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/"); check "PWA shell" "$code" 200
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/manifest.webmanifest"); check "manifest" "$code" 200
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/api/modes"); check "modes" "$code" 200
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/api/podcast/nope.wav"); check "missing podcast 404" "$code" 404

CID=$(curl -s -X POST "$BASE/api/conversations" -H 'Content-Type: application/json' -d '{}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')
[ -n "$CID" ] && ok "create conversation" || bad "create conversation"

out=$(curl -s -X POST "$BASE/api/stt" -F "file=@$APP/models/cohere-transcribe-2.0/tests/audio/en_us-1671__row_000110.wav" -F "language=en")
echo "$out" | grep -qi '"language":"en"' && ok "STT english + language tag" || bad "STT english ($out)"

out=$(curl -s -X POST "$BASE/api/stt" -F "file=@$APP/app/voices/da_ref.wav" -F "language=da")
echo "$out" | grep -qi '"language":"da"' && ok "STT danish + language tag" || bad "STT danish ($out)"

code=$(curl -s -o /tmp/mia_tts_en.wav -w '%{http_code}' -X POST "$BASE/api/tts" -H 'Content-Type: application/json' -d '{"text":"Testing the English voice.","language":"en"}'); check "TTS english" "$code" 200
file /tmp/mia_tts_en.wav | grep -q WAVE && ok "TTS english is wav" || bad "TTS english wav"
code=$(curl -s -o /tmp/mia_tts_da.wav -w '%{http_code}' -X POST "$BASE/api/tts" -H 'Content-Type: application/json' -d '{"text":"Hej, det er en test.","language":"da","voice":"da_fast"}'); check "TTS danish fast" "$code" 200

start=$(date +%s%N)
curl -sN -X POST "$BASE/api/chat" -H 'Content-Type: application/json' -d "{\"conversation_id\":\"$CID\",\"text\":\"Say hi in one short sentence.\",\"tone\":\"warm\",\"max_tokens\":40}" > /tmp/mia_chat.sse
end=$(date +%s%N)
grep -q '"type": "delta"' /tmp/mia_chat.sse && ok "chat streams deltas" || bad "chat streams"
grep -q '"type": "done"' /tmp/mia_chat.sse && ok "chat completes" || bad "chat completes"
ms=$(( (end-start)/1000000 )); echo "  ..   chat turn took ${ms} ms"

code=$(curl -s -o /dev/null -w '%{http_code}' -X PATCH "$BASE/api/conversations/$CID" -H 'Content-Type: application/json' -d '{"title":"smoke"}'); check "patch conversation" "$code" 200
code=$(curl -s -o /dev/null -w '%{http_code}' -X DELETE "$BASE/api/conversations/$CID"); check "delete conversation" "$code" 200

# casts: built-ins listed, runtime cast round-trips, bad id rejected
code=$(curl -s -o /tmp/mia_casts.json -w '%{http_code}' "$BASE/api/casts"); check "casts list" "$code" 200
grep -q '"waveform"' /tmp/mia_casts.json && ok "waveform cast listed" || bad "waveform cast listed"
code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/api/casts" -H 'Content-Type: application/json' \
  -d '{"id":"smoke-cast","label":"Smoke","hosts":[{"name":"A","voice":"sesame_turbo"},{"name":"B","voice":"pocket_marius"}]}')
check "cast create" "$code" 200
grep -q '"smoke-cast"' <(curl -s "$BASE/api/casts") && ok "cast persisted" || bad "cast persisted"
code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/api/casts" -H 'Content-Type: application/json' \
  -d '{"id":"Bad Id!","label":"x","hosts":[{"name":"A","voice":"v"}]}')
check "cast invalid id" "$code" 400
code=$(curl -s -o /dev/null -w '%{http_code}' -X DELETE "$BASE/api/casts/smoke-cast"); check "cast delete" "$code" 200

echo
echo "passed: $PASS  failed: $FAIL"
[ "$FAIL" -eq 0 ]
