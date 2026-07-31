"""
app.py — KB 세이프가드 Flask 서비스 (API + 데모 UI, 모듈 1+2 통합)

로컬 개발: python3 app.py               (0.0.0.0:8888)
배포     : gunicorn -w 4 -b 0.0.0.0:$PORT app:app   (Dockerfile 참고)

이 파일은 라우팅과 요청/응답 변환만 담당한다. 판정 로직은 전부 safe_qr_lens.SafeQRLens
(모듈 1) / complaint_advisor.ComplaintAdvisor(모듈 2)에 있으므로, 여기서는 절대 판정
규칙을 재구현하지 않는다 — 그러면 서비스마다 로직이 갈라진다.

모듈 2는 멀티턴 채팅이다(/api/chat*) — 대화 상태(ChatSession)는 서버 프로세스 메모리에
둔다. 이건 프로토타입 한계다: gunicorn을 워커 여러 개로 띄우면 같은 세션이 다른 워커로
가는 순간 대화가 끊긴다. 실서비스라면 Redis 등 외부 세션 저장소로 바꿔야 한다 — 데모
목적에서는 개발서버(단일 프로세스)로 충분하고, 그 한계를 여기 명시해 둔다.

각 턴은 "즉시 표시 후 교체" 패턴을 그대로 따른다:
  1) POST /api/chat         로컬 판정/후속답변(≈180ms, 후속질문은 더 빠름) — 항상 성공
  2) POST /api/chat/polish  turn()이 polishable=True를 반환했을 때만 호출. LLM으로 다듬기
                            (1~5초) — 실패해도 무해(text:null, 로컬 답변 유지)
"""
import os
import time

from flask import Flask, jsonify, render_template, request

from complaint_advisor import ChatSession, ComplaintAdvisor, polish_with_llm
from safe_qr_lens import SafeQRLens, nearby_reports

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(HERE, "templates"), static_folder=os.path.join(HERE, "static"))

_engine = None
_boot_error = None
_advisor = None
_advisor_error = None

@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response

_CHAT_SESSIONS = {}          # session_id -> ChatSession (프로토타입 한계 — 위 모듈 설명 참고)
_CHAT_SESSIONS_MAX = 500     # 데모용 상한. 넘으면 가장 오래된 세션부터 정리한다.


def get_engine():
    """지연 초기화 + 실패 캐시. gunicorn 워커마다 한 번씩 로드된다."""
    global _engine, _boot_error
    if _engine is None and _boot_error is None:
        try:
            _engine = SafeQRLens()
        except Exception as e:  # noqa: BLE001 — 부팅 실패 사유를 /healthz에 그대로 노출하기 위함
            _boot_error = f"{type(e).__name__}: {e}"
    return _engine


def get_advisor():
    """모듈 1의 get_engine()과 동일한 지연 초기화 + 실패 캐시 패턴."""
    global _advisor, _advisor_error
    if _advisor is None and _advisor_error is None:
        try:
            _advisor = ComplaintAdvisor()
        except Exception as e:  # noqa: BLE001
            _advisor_error = f"{type(e).__name__}: {e}"
    return _advisor


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/advisor")
def advisor_page():
    return render_template("advisor.html")


def _get_or_create_session(session_id: str, advisor: ComplaintAdvisor) -> ChatSession:
    session = _CHAT_SESSIONS.get(session_id)
    if session is None:
        if len(_CHAT_SESSIONS) >= _CHAT_SESSIONS_MAX:
            _CHAT_SESSIONS.pop(next(iter(_CHAT_SESSIONS)))  # 데모용 단순 정리(엄밀한 LRU 아님)
        session = ChatSession(advisor)
        _CHAT_SESSIONS[session_id] = session
    return session


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """대화 한 턴을 처리한다 — 항상 LLM 없이 먼저 답한다("즉시 표시" 절반)."""
    advisor = get_advisor()
    if advisor is None:
        return jsonify({"error": f"상담 엔진 초기화 실패: {_advisor_error}"}), 500

    data = request.get_json(force=True, silent=True) or {}
    session_id = (data.get("session_id") or "").strip()
    message = (data.get("message") or "").strip()
    if not session_id:
        return jsonify({"error": "session_id가 필요합니다"}), 400
    if not message:
        return jsonify({"error": "message가 필요합니다"}), 400

    session = _get_or_create_session(session_id, advisor)
    t0 = time.perf_counter()
    turn = session.turn(message)
    turn["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return jsonify(turn)


@app.route("/api/chat/polish", methods=["POST"])
def api_chat_polish():
    """직전 turn()의 case_summary를 LLM으로 다듬는다 — "교체" 절반.

    turn()이 polishable=False(이미 후속질문 답변이거나 LLM이 만든 문장)를 반환했다면
    프론트가 애초에 이 엔드포인트를 부르지 않는다. 실패·타임아웃·키 없음이면
    {"text": null}을 반환한다(500이 아니다) — 로컬 답변을 그대로 유지하면 되는
    정상 동작이지 에러가 아니다.
    """
    advisor = get_advisor()
    if advisor is None:
        return jsonify({"error": f"상담 엔진 초기화 실패: {_advisor_error}"}), 500

    data = request.get_json(force=True, silent=True) or {}
    session_id = (data.get("session_id") or "").strip()
    session = _CHAT_SESSIONS.get(session_id)
    if session is None or session.last_advice is None:
        return jsonify({"text": None})

    prompt = advisor.build_llm_prompt(session.last_advice)
    polished = polish_with_llm(prompt)  # None이면 그대로 통과
    return jsonify(polished or {"text": None})


@app.route("/api/chat/reset", methods=["POST"])
def api_chat_reset():
    data = request.get_json(force=True, silent=True) or {}
    session_id = (data.get("session_id") or "").strip()
    _CHAT_SESSIONS.pop(session_id, None)
    return jsonify({"ok": True})


@app.route("/api/stt", methods=["POST"])
def api_stt():
    """서버 STT 백엔드 자리. 기본(STT_BACKEND=none)은 브라우저 Web Speech API를 쓰라고
    안내한다 — 어댑터 함수만 추가하면(whisper/clova/google) UI 수정 없이 교체된다."""
    backend = os.environ.get("STT_BACKEND", "none")
    if backend == "none":
        return jsonify({"error": "서버 STT가 설정되지 않았습니다. 브라우저 음성인식을 사용하세요.",
                        "backend": backend}), 501
    return jsonify({"error": f"STT_BACKEND={backend} 어댑터가 아직 구현되지 않았습니다."}), 501


@app.route("/api/scan", methods=["POST"])
def api_scan():
    engine = get_engine()
    if engine is None:
        return jsonify({"error": f"엔진 초기화 실패: {_boot_error}"}), 500

    data = request.get_json(force=True, silent=True) or {}
    url = (data.get("url") or "").strip()
    if not url:
        return jsonify({"error": "url이 필요합니다"}), 400

    def _f(v):
        try:
            return float(v) if v is not None and v != "" else None
        except (TypeError, ValueError):
            return None

    lat, lng = _f(data.get("lat")), _f(data.get("lng"))
    deep = bool(data.get("deep", True))
    result = engine.check(url, lat=lat, lng=lng, deep=deep)
    return jsonify(result)


@app.route("/api/report", methods=["POST"])
def api_report():
    engine = get_engine()
    if engine is None:
        return jsonify({"error": f"엔진 초기화 실패: {_boot_error}"}), 500

    data = request.get_json(force=True, silent=True) or {}
    url = (data.get("url") or "").strip()
    try:
        lat = float(data.get("lat"))
        lng = float(data.get("lng"))
    except (TypeError, ValueError):
        return jsonify({"error": "url, lat, lng가 필요합니다"}), 400
    if not url:
        return jsonify({"error": "url이 필요합니다"}), 400

    place = (data.get("place") or "").strip()
    entry = engine.add_report(url, lat, lng, place=place)
    return jsonify({"ok": True, "report": entry})


@app.route("/api/nearby")
def api_nearby():
    engine = get_engine()
    if engine is None:
        return jsonify({"error": f"엔진 초기화 실패: {_boot_error}"}), 500
    try:
        lat = float(request.args.get("lat"))
        lng = float(request.args.get("lng"))
    except (TypeError, ValueError):
        return jsonify({"error": "lat, lng 쿼리 파라미터가 필요합니다"}), 400
    radius = float(request.args.get("radius", 50))
    reports = nearby_reports(lat, lng, engine.data.get("qshing_reports", []), radius_m=radius)
    return jsonify({"count": len(reports), "reports": reports})


@app.route("/api/stats")
def api_stats():
    engine = get_engine()
    meta = dict(engine.bundle.meta) if engine else {}
    report_path = os.path.join(HERE, "artifacts", "report.md")
    report_md = None
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as f:
            report_md = f.read()
    return jsonify({
        "meta": meta,
        "heads_loaded": {
            "student_onnx": bool(engine and engine.bundle.onnx_session is not None),
            "gbdt": bool(engine and engine.bundle.gbdt_bundle is not None),
            "meta_learner": bool(engine and engine.bundle.gbdt_bundle and engine.bundle.gbdt_bundle.get("meta_learner") is not None),
            "conformal": bool(engine and engine.bundle.conformal is not None),
        },
        "report_md": report_md,
    })


@app.route("/healthz")
def healthz():
    ok = _boot_error is None and _advisor_error is None
    return jsonify({
        "status": "ok" if ok else "degraded",
        "boot_error": _boot_error,
        "advisor_error": _advisor_error,
    }), (200 if ok else 500)


@app.route("/readyz")
def readyz():
    engine = get_engine()
    advisor = get_advisor()
    ready = engine is not None and advisor is not None
    return jsonify({
        "ready": ready,
        "model_heads_loaded": bool(engine and engine.bundle.ready),
        "advisor_embeddings_loaded": bool(advisor and advisor.corpus.embed.ready),
    }), (200 if ready else 503)


if __name__ == "__main__":
    get_engine()    # 첫 요청 지연을 없애기 위해 기동 시점에 미리 로드
    get_advisor()   # 임베딩 모델(ONNX) 로드도 미리 끝내둔다
    port = int(os.environ.get("PORT", 8888))
    app.run(host="0.0.0.0", port=port, debug=False)
