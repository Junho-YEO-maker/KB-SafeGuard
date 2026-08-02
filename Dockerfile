# 안심 QR 렌즈 — 배포 이미지
#
# 학습(torch/transformers, A100)은 이 이미지 밖 개발 컨테이너에서 train.py로 미리 끝내고,
# 그 결과물(artifacts/)만 여기 담는다. 그래서 이 이미지는 torch 없이 onnxruntime(13MB급)만으로
# 어느 서버에서든 동일하게 뜬다 — "온디바이스급 경량 배포"라는 설계가 실제로 검증되는 지점이다.
#
# 학습 컨테이너와 파이썬·scikit-learn 버전을 반드시 맞춘다(3.8 / 1.3.2) — 어긋나면 gbdt.joblib
# 로드가 깨질 수 있다.

FROM python:3.8-slim

# lightgbm은 런타임에 libgomp(OpenMP)가 필요하다. curl은 헬스체크용.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# 배포에 필요한 파일만 명시적으로 복사한다 — train.py/evaluate.py/data/는 넣지 않는다
# (넣어도 동작엔 지장 없지만, torch 없는 이 이미지에서 실수로 import되면 바로 깨지므로 아예 제외한다).
# app.py가 complaint_advisor를 import하므로 상담 모듈과 규정 코퍼스도 반드시 함께 넣는다.
# static/은 QR 카메라 스캔에 쓰는 jsQR.js가 들어 있어 빠지면 데모 화면이 깨진다.
COPY safe_qr_lens.py complaint_advisor.py app.py mock_data.json kb_regulations.json ./
COPY templates/ ./templates/
COPY static/ ./static/
COPY artifacts/ ./artifacts/

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

ENV PORT=8000 \
    WORKERS=4 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f "http://127.0.0.1:${PORT}/healthz" || exit 1

CMD ["sh", "-c", "gunicorn -w ${WORKERS} -b 0.0.0.0:${PORT} --timeout 30 app:app"]
