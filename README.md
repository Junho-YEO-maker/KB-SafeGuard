# 🛡️ 안심 QR 렌즈 (Safe QR Lens)

> "찍는 순간, 이미 안전하다." — 은행 앱으로 QR 결제를 시도하는 즉시 백그라운드에서 AI가
> 큐싱(가짜 QR)·피싱 여부를 판별하는 Zero-Friction 금융 보안 에이전트 프로토타입.

전체 설계 배경과 근거는 [`.claude/plans/proud-nibbling-kurzweil.md`](../../.claude/plans/proud-nibbling-kurzweil.md)를,
실측 성능은 [`artifacts/report.md`](artifacts/report.md)를 참고한다.

## 빠른 시작 (다른 서버에 배포)

학습된 `artifacts/`가 이미 저장소에 포함되어 있으므로, GPU도 재학습도 필요 없다. Docker만 있으면 된다.

```bash
git clone <repo> && cd KB      # 혹은 이 디렉터리를 그대로 옮긴다
docker compose up -d --build
curl http://localhost:8000/healthz     # {"status":"ok","boot_error":null}
```

브라우저에서 `http://<서버IP>:8000` 접속 → 시나리오 버튼 4개로 즉시 체험 가능.

포트/워커 수는 환경변수로 조절한다:

```bash
PORT=9000 WORKERS=8 docker compose up -d --build
```

## 아키텍처 한 줄 요약

```
QR 스캔 → Tier0(화이트리스트/호모글리프/콤보스쿼팅, ~0ms)
        → Tier1(Student ONNX + LightGBM 스태킹 앙상블, ~5ms, CPU)
        → (WARN/ABSTAIN일 때만) Tier2 심층검증(비동기, DNS)
```

핵심 설계 결정과 그 근거는 `safe_qr_lens.py`와 `train.py` 상단 docstring 및 각 함수 주석에
그대로 남겨두었다 — 코드가 곧 설계 문서가 되도록 했다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `safe_qr_lens.py` | 추론 엔진. `SafeQRLens.check(url, lat, lng)` 단일 진입점 + `TOOL_SPEC`(상위 에이전트 function-calling 스키마). **배포되는 유일한 모델 코드.** |
| `train.py` | 학습 파이프라인. 실시간 위협 피드 6종 수집 → 편향 제거 → 시간분할 → Teacher(URL-BPE Transformer, A100) → Student(Char-CNN) 지식증류 → ONNX → LightGBM → 스태킹 → `artifacts/` 저장. |
| `evaluate.py` | `artifacts/report.md` 생성. 참고 논문 baseline 재현, TESSERACT 시간분할/AUT, 저FPR 운영점, 적대적 공격 6종, Ablation, 외부 벤치마크 일반화 평가, 지연시간. |
| `app.py` | Flask API + 데모 UI 서버. |
| `templates/index.html` | 폰 목업 데모 화면 (외부 CDN 없음 — 오프라인 시연 가능). |
| `mock_data.json` | 은행 가맹점 화이트리스트(목업) / 공식 금융·공공기관 도메인(**실데이터**, 586건, 브랜드 위조 탐지용) / 큐싱 신고 좌표(목업). |
| `data/kisa_phishing_2023.csv` | KISA(한국인터넷진흥원) 공개 2023년 피싱사이트 URL 27,582건(실제 신고일 포함) — 학습 피드 6번째로 사용. |
| `data/dataset_phishing_external.csv` | Mendeley "Web page phishing detection" 공개 벤치마크 11,430건 — 학습에는 쓰지 않고 `evaluate.py`의 외부 일반화 평가 전용. |
| `data/whitelist/`, `data/build_whitelist.py` | `mock_data.json`의 `official_domains`를 만든 원본 CSV(금융사·공공기관 254+591건)와 병합 스크립트. 재현·추가 반영용. |
| `artifacts/` | 학습 산출물. `student.onnx`(~2MB) `gbdt.joblib` `ngram_lm.npz` `conformal.npz` `meta.json` `report.md`. |

## 재학습 (선택)

GPU(권장: CUDA 11.3+, 학습에 A100 80GB 사용)가 있는 환경에서:

```bash
pip install -r requirements.txt
python3 train.py --full      # 수십 분 소요. 인자 없이 실행하면 FAST(검증용 소규모) 모드
python3 evaluate.py --full   # artifacts/report.md 갱신
```

`train.py`는 데이터를 `data/`에 캐싱하므로 재실행 시 `--rebuild`를 주지 않으면 캐시를 재사용한다.
Teacher(Transformer) 학습에 실패하거나 GPU가 없으면 자동으로 Student가 hard-label 직접학습으로
폴백한다 — 파이프라인이 죽지 않는다 (`safe_qr_lens.py`의 graceful degradation과 같은 철학).

## API

| 엔드포인트 | 설명 |
|---|---|
| `GET /` | 데모 UI |
| `POST /api/scan` | `{url, lat?, lng?, deep?}` → 판정 결과 (`SafeQRLens.check()` 그대로) |
| `POST /api/report` | `{url, lat, lng, place?}` → 큐싱 신고 접수 |
| `GET /api/nearby?lat=&lng=&radius=` | 반경 내 큐싱 신고 조회 |
| `GET /api/stats` | 모델 메타·헤드 로드 상태·평가 리포트 |
| `GET /healthz` | 배포 헬스체크 |
| `GET /readyz` | 모델 로드 완료 여부 |

`check()` 응답 스키마와 판정 규칙은 `safe_qr_lens.py`의 `SafeQRLens.check()` 및 `build_ui()`
docstring/주석 참고.

## 상위 에이전트 통합

```python
from safe_qr_lens import SafeQRLens, TOOL_SPEC   # TOOL_SPEC: function-calling 스키마

lens = SafeQRLens()
result = lens.check(url, lat=lat, lng=lng)
# result["verdict"] in {"SAFE","WARN","BLOCK","ABSTAIN"}
# result["ui"] 에 화면에 그대로 쓸 문구·액션이 포함되어 있어 표시 로직을 중복 구현하지 않는다.
```

## 알려진 한계 (정직하게 기록)

- **정상 도메인의 실제 등록/재확인 날짜를 모른다.** Tranco 상위 도메인에 관측 기간 균등분산
  타임스탬프를 근사로 부여했다 — 진짜 등록일이 아니다. 그 결과 시간분할 테스트셋은 정상보다
  악성이 상대적으로 최근 날짜에 쏠려 있다(자세한 수치는 `report.md` 상단 참고). 실서비스
  스캔 트래픽은 반대로 정상이 압도적으로 많으므로, **accuracy·F1보다 저FPR 운영점(TPR@FPR)이
  실제 배포 성능을 더 정직하게 대변한다.**
- eTLD+1(등록가능도메인) 판정은 Public Suffix List 전체가 아니라 대표적인 다단 접미사만
  하드코딩한 근사치다 (`train.py::registrable_domain`).
- Tier2(WHOIS/DNS 심층검증)는 실제 WHOIS API 대신 DNS 해석 가능 여부를 대리 신호로 쓴다 —
  구조(비동기·WARN에서만 호출)를 증명하기 위한 프로토타입 단순화.
- `mock_data.json`의 `official_domains`(브랜드 위조 탐지 대상, 586건)는 금융사·공공기관 공식 도메인 실데이터로 교체했지만, `merchants`(가맹점 화이트리스트)·`qshing_reports`(신고 DB)는 여전히 시연용 목업 데이터다.
