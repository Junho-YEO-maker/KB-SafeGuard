"""
desktop_app.py — KB 세이프가드 데스크톱 앱 진입점

Flask 서버를 백그라운드 스레드에서 실행하고, PyWebView로 네이티브 창에 UI를 표시한다.
기존 app.py(Flask 라우팅)와 safe_qr_lens.py / complaint_advisor.py 코드를 그대로 재사용하므로
판정 로직이 분기되지 않는다.

실행:
    pip install -r requirements-desktop.txt
    python desktop_app.py

종료: 창을 닫으면 Flask 서버 스레드도 함께 종료된다(daemon=True).
"""
import os
import sys
import socket
import threading
import time
import logging

# ── PyInstaller 번들 모드 지원 ──
# PyInstaller가 .exe로 패키징하면, 런타임에 데이터 파일들을 임시 디렉터리(_MEIPASS)에
# 풀어놓는다. 이 경로를 sys.path와 작업 디렉터리에 반영해야 Flask가 templates/,
# static/, artifacts/ 등을 찾을 수 있다.
if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
    _BUNDLE_DIR = sys._MEIPASS
    os.chdir(_BUNDLE_DIR)
    if _BUNDLE_DIR not in sys.path:
        sys.path.insert(0, _BUNDLE_DIR)
else:
    _BUNDLE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── 로그: 데스크톱 실행 시 콘솔 출력 최소화 ──
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("desktop")

# ── 로딩 화면 HTML — 모델 로드가 끝날 때까지 표시한다 ──
_LOADING_HTML = """
<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KB 세이프가드 — 시작 중</title>
<style>
  :root { --bg: #0b1220; --text: #eef2fb; --sub: #8fa0c2; --accent: #4f7cff; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(1200px 600px at 50% 40%, #16213a 0%, var(--bg) 60%);
    color: var(--text); min-height: 100vh;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Pretendard, sans-serif;
  }
  .logo { font-size: 72px; margin-bottom: 24px; animation: float 2.5s ease-in-out infinite; }
  @keyframes float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-12px); }
  }
  h1 { font-size: 28px; margin-bottom: 8px; letter-spacing: -0.02em; }
  .sub { color: var(--sub); font-size: 14px; margin-bottom: 36px; }
  .percent-text { font-size: 20px; font-weight: bold; color: var(--accent); margin-bottom: 12px; }
  .progress-track {
    width: 260px; height: 6px; background: #1e293b; border-radius: 999px; overflow: hidden;
  }
  .progress-bar {
    width: 0%; height: 100%; background: var(--accent); border-radius: 999px;
    transition: width 0.1s linear;
  }
  .status { color: var(--sub); font-size: 12px; margin-top: 18px; }
</style>
</head>
<body>
  <div class="logo">🛡️</div>
  <h1>KB 세이프가드</h1>
  <p class="sub">안심 QR 렌즈 · 사후 대처 도우미</p>
  <div class="percent-text" id="percent">0%</div>
  <div class="progress-track"><div class="progress-bar" id="pbar"></div></div>
  <p class="status" id="status">AI 모델을 로드하고 있습니다...</p>
  <script>
    const CHECK_URL = '__HEALTHZ_URL__';
    const MAIN_URL  = '__MAIN_URL__';
    let progress = 0;
    
    const progInterval = setInterval(() => {
      // 천천히 99%에 수렴하게 만든다
      progress += (99 - progress) * 0.04;
      if (progress > 99.9) progress = 99.9;
      
      const p = Math.floor(progress);
      document.getElementById('percent').textContent = p + '%';
      document.getElementById('pbar').style.width = progress + '%';
      
      if (p < 30) document.getElementById('status').textContent = 'AI 모델을 로드하고 있습니다...';
      else if (p < 60) document.getElementById('status').textContent = '보안 엔진을 초기화하고 있습니다...';
      else if (p < 90) document.getElementById('status').textContent = '상담 어시스턴트를 준비하고 있습니다...';
      else document.getElementById('status').textContent = '거의 다 되었습니다...';
    }, 100);

    function poll() {
      fetch(CHECK_URL).then(async r => {
        if (r.ok) {
          clearInterval(progInterval);
          document.getElementById('percent').textContent = '100%';
          document.getElementById('pbar').style.width = '100%';
          document.getElementById('status').textContent = '완료되었습니다! 시작합니다...';
          setTimeout(() => { window.location.href = MAIN_URL; }, 500);
        } else {
          const data = await r.json().catch(() => ({}));
          const errMsg = data.boot_error || data.advisor_error || "알 수 없는 에러";
          clearInterval(progInterval);
          document.getElementById('status').textContent = '에러 발생: ' + errMsg;
          document.getElementById('status').style.color = 'red';
        }
      }).catch(() => setTimeout(poll, 800));
    }
    setTimeout(poll, 500);
  </script>
</body>
</html>
"""


def _find_free_port(start: int = 18881, end: int = 18981) -> int:
    """로컬에서 사용 가능한 포트를 찾는다. 다른 앱과 충돌을 피하기 위함."""
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"포트 {start}–{end} 범위에서 사용 가능한 포트를 찾지 못했습니다.")


def _start_flask(port: int) -> None:
    try:
        from app import app, get_engine, get_advisor

        log.info("모델 로드 중...")
        get_engine()
        get_advisor()
        log.info("모델 로드 완료. Flask 서버 시작 (port %d)", port)

        werkzeug_log = logging.getLogger("werkzeug")
        werkzeug_log.setLevel(logging.WARNING)

        app.run(
            host="127.0.0.1",
            port=port,
            debug=False,
            use_reloader=False,
            threaded=True,
        )
    except Exception as e:
        import traceback
        with open(r"C:\Users\asap0\Desktop\genon\data\KB\error_log.txt", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        log.error("Flask 서버 스레드 오류: %s", e)


def main() -> None:
    """메인: 로딩 화면을 먼저 보여주고, Flask 서버가 준비되면 자동 전환한다."""
    try:
        import webview
    except ImportError:
        print(
            "오류: pywebview가 설치되지 않았습니다.\n"
            "  pip install -r requirements-desktop.txt\n"
            "를 먼저 실행해주세요.",
            file=sys.stderr,
        )
        sys.exit(1)

    # 작업 디렉터리를 앱 위치로 고정 — 상대경로(templates/, artifacts/)가 깨지지 않도록
    os.chdir(_BUNDLE_DIR)

    port = _find_free_port()
    log.info("데스크톱 앱 시작 — 포트 %d", port)

    main_url = f"http://127.0.0.1:{port}"
    healthz_url = f"{main_url}/healthz"

    # 로딩 화면 HTML에 실제 URL 주입
    loading_html = _LOADING_HTML.replace("__HEALTHZ_URL__", healthz_url).replace("__MAIN_URL__", main_url)

    import sys
    sys.stderr = open(r"C:\Users\asap0\Desktop\genon\data\KB\stderr.txt", "w", encoding="utf-8")
    sys.stdout = sys.stderr
    
    log.info("Pre-importing heavy modules to prevent background thread deadlock...")
    import onnxruntime
    import scipy
    import lightgbm
    import sklearn
    log.info("Pre-import complete.")

    # Flask를 데몬 스레드로 실행 (창 닫으면 같이 종료)
    server_thread = threading.Thread(target=_start_flask, args=(port,), daemon=True)
    server_thread.start()

    # ── PyWebView 창 생성: 로딩 화면을 먼저 표시 ──
    window = webview.create_window(
        title="KB 세이프가드 — 안심 QR 렌즈",
        html=loading_html,          # 서버 준비 전이라 HTML을 직접 로드
        width=1280,
        height=900,
        min_size=(900, 650),
        text_select=True,
    )

    # OS별 최적 렌더러 선택 (자동 감지)
    # Windows: EdgeChromium → MSHTML 순
    # macOS: WebKit (기본)
    # Linux: GTK WebKit2 → Qt WebEngine 순
    webview.start(
        debug=False,              # True로 바꾸면 개발자도구 활성화
        private_mode=False,       # 카메라 권한 등 유지
    )

    log.info("앱 종료.")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
