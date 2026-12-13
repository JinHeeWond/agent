# 데모 GIF 녹화 스크립트 (https://github.com/charmbracelet/vhs)
#
#   brew install vhs            # macOS  (Windows: scoop install vhs / winget install charmbracelet.vhs)
#   vhs demo/demo.tape          # 저장소 루트에서 실행 → docs/demo.gif 생성
#
# 실제 Gemini·Tavily API를 호출하므로 .env에 키가 있어야 한다.
# 응답 시간이 길면 아래 Sleep 값을 늘린다. 녹화 후 PlaybackSpeed로 대기 구간을 빠르게 돌린다.

Output docs/demo.gif

Set Shell "bash"
Set FontSize 15
Set Width 1200
Set Height 760
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms
Set PlaybackSpeed 2

Hide
Type "clear" Enter
Show

Type "python -m getitdone_agent" Enter
Sleep 3s

# 1) 모호한 요청 → 객관식 명확화 질문
Type "Write a report" Enter
Sleep 12s

# 2) 답변 → 계획 → 검색 → 초안 → 리플렉션
Type "EV market in South Korea vs Japan in 2025, for an investor memo" Enter
Sleep 90s

Type "quit" Enter
Sleep 2s
