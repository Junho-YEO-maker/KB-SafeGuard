# 🛡️ KB 세이프가드

> "찍는 순간, 이미 안전하다." — 은행 앱으로 QR 결제를 시도하는 즉시 백그라운드에서 AI가
> 큐싱(가짜 QR)·피싱 여부를 판별하는 Zero-Friction 금융 보안 프로토타입.

두 축으로 구성된다:

1. **안심 QR 렌즈** (`safe_qr_lens.py`) — 결제 *전* 방어. Tier0/1/2 계층 검증으로 큐싱·피싱 차단.
2. **AI 상담 어시스턴트** (`complaint_advisor.py`) — 피해 발생 *후* 대응. KB 규정 근거로
   골든타임 긴급도를 판정하고 액션플랜·근거조문·신청서 초안을 제시한다. 자율 행동 없이
   안내만 하므로 의도적으로 '에이전트'가 아닌 '어시스턴트'로 명명했다.


## 빠른 시작

학습된 `artifacts/`가 이미 저장소에 포함되어 있으므로 **실행에는 GPU도 재학습도 필요 없다.**
(재학습에만 GPU가 필요하다 — 아래 '재학습' 참고.)

---

### ⭐ A. 코드 이외에 제출 파일로 첨부된 `.exe` 하나만 실행 — 설치·설정 전혀 없음 (가장 빠른 확인 방법)

**제출된 파일 중 첨부된 `KB세이프가드.exe`를 내려받아 더블클릭하면 끝이다.**
Python도, Docker도, `pip install`도, `.env` 설정도 필요 없다. 모델과 설정이 실행파일 안에
api key를 포함한 필요 파일들이 전부 들어 있어 **다운로드 → 실행 → 즉시 동작(end-to-end)** 한다. 창이 뜨면 그대로 시연하면 된다.

> ## ⚠️ Windows 보안 경고는 무시하고 실행하세요
>
> 실행하면 파란 화면으로 **"Windows의 PC 보호"(SmartScreen)** 경고가 뜹니다.
> **바이러스가 아니라, 유료 코드 서명 인증서가 없는 모든 개인 개발자 프로그램에 뜨는 경고입니다.**
>
> **→ `추가 정보` 클릭 → `실행` 버튼 클릭**
>
> 이 두 번만 누르면 정상 실행됩니다. (macOS라면 `우클릭 → 열기 → 열기`)
>
> 백신이 격리했다면 예외 처리 후 다시 실행하면 됩니다. 처음 실행은 압축 해제 때문에
> **10~30초** 걸릴 수 있으니 창이 바로 안 떠도 기다려 주세요.

첫 화면이 QR 렌즈, 상단 메뉴에서 상담 어시스턴트로 이동할 수 있다.

> 💡 **시연 전 워밍업**: 창이 뜨면 시나리오 버튼을 **한 번 미리 눌러 두자.** 첫 스캔만
> ONNX 세션 초기화로 ~8초 걸리고, 그 뒤로는 50~80ms로 동작한다.

아래 B~D는 소스에서 직접 돌려보거나 서버에 배포할 때만 필요하다.

---

### B. 로컬에서 바로 실행 — Docker 불필요

Python 3.8+ 만 있으면 된다. 프로젝트 폴더에서:

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install flask lightgbm onnxruntime scikit-learn numpy joblib
.\.venv\Scripts\python.exe app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
./.venv/bin/pip install flask lightgbm onnxruntime scikit-learn numpy joblib
./.venv/bin/python app.py
```

브라우저에서 **http://localhost:8888** (QR 렌즈) · **http://localhost:8888/advisor** (상담 어시스턴트).
종료는 `Ctrl+C`. 포트 변경은 환경변수 `PORT`로 한다(`PORT=9000`).

> **왜 `requirements-serve.txt`를 안 쓰나:** 그 파일은 배포 이미지(Python 3.8)와 pickle 호환을
> 보장하려고 버전을 핀 고정해 둔 것이라 최신 파이썬(3.12/3.13)에서는 설치가 실패한다.
> 위처럼 버전 없이 설치해도 `gbdt.joblib`은 정상 로드되는 것을 확인했다.

> ⚠️ **시연 전 워밍업 필수.** 서버 기동 후 **첫 스캔 1회만 ~8초** 걸린다(ONNX 세션 초기화).
> 두 번째 요청부터는 50~80ms로 정상이다. 시연 시작 전에 시나리오 버튼을 한 번 눌러 두자.

### 선택: LLM 문장 다듬기 켜기 (`.env`) — 소스 실행 시에만 필요

배포된 `.exe`(A)에는 설정이 포함되어 있으므로 이 절은 건너뛰어도 된다.

**`.env` 없이도 전부 동작한다.** 상담 어시스턴트는 로컬 결정론 로직만으로 완결되며, LLM은
이미 확정된 문장의 '톤'만 다듬는 선택적 장식 계층이다(조문·절차·금액을 새로 만들지 못하도록
입력이 제한된다). 키가 없으면 `/api/chat/polish`가 `{"text": null}`을 돌려주고 로컬 답변이
그대로 유지된다 — 에러가 아니다.

켜려면 프로젝트 루트에 `.env`를 만든다:

```bash
cp .env.example .env        # Windows PowerShell: copy .env.example .env
```

`.env`를 열어 키를 채운다:

```ini
OPENROUTER_API_KEY=sk-or-v1-...        # https://openrouter.ai 에서 발급
OPENROUTER_MODEL=google/gemini-2.5-flash-lite
LLM_TIMEOUT_S=6
```

서버를 재시작하면 적용된다. `python-dotenv` 설치는 필요 없다 — `complaint_advisor.py`가
`.env`를 직접 읽는다(`_load_dotenv()`). Docker로 띄울 때는 `docker-compose.yml`에
`env_file: .env`를 추가해야 주입된다.

전체 항목 설명은 `.env.example` 주석 참고. `LAW_API_OC`(국가법령정보센터)는 조문 원문
검증(`--verify`) 전용이라 시연에는 필요 없다.

> `.env`는 `.gitignore`·`.dockerignore`로 제외되어 있어 커밋·이미지에 포함되지 않는다.

### 카메라 QR 스캔을 쓰려면

브라우저는 **`localhost` 또는 HTTPS에서만** 카메라를 허용한다(secure context 규칙).
`http://192.168.x.x:8888` 처럼 IP로 접속하면 카메라 버튼이 동작하지 않는다 — 이때는
시나리오 버튼으로 시연하거나, 아래 중 하나를 쓴다:

- 시연용 PC에서 `http://localhost:8888`로 직접 연다 (가장 간단)
- 휴대폰으로 시연해야 한다면 `ssh -R`/ngrok 등으로 HTTPS 터널을 붙인다
- 데스크톱 앱(`python desktop_app.py`)으로 띄운다 — 내부적으로 localhost라 카메라가 동작한다

### C. Docker로 실행 (서버 배포용)

```bash
git clone <repo> && cd KB-SafeGuard    # 혹은 이 디렉터리를 그대로 옮긴다
docker compose up -d --build
curl http://localhost:8000/healthz     # {"status":"ok","boot_error":null}
```

브라우저에서 `http://<서버IP>:8000`, 상담 어시스턴트는 `http://<서버IP>:8000/advisor`.
포트/워커 수는 환경변수로 조절한다:

```bash
PORT=9000 WORKERS=8 docker compose up -d --build
```

> ⚠️ **상담 어시스턴트를 시연한다면 `WORKERS=1`로 띄운다.** 대화 상태(ChatSession)를 워커
> 프로세스 메모리에 두기 때문에, 워커가 여러 개면 같은 세션이 다른 워커로 가는 순간 대화가
> 끊긴다(`app.py` 상단 docstring 참고). QR 렌즈만 시연한다면 무관하다.

### D. 데스크톱 앱을 소스에서 실행

A의 `.exe`와 같은 화면을 소스에서 띄운다(빌드 전 확인용).

```bash
pip install -r requirements-desktop.txt
python desktop_app.py      # PyWebView 네이티브 창. 창을 닫으면 서버도 함께 종료된다.
```

`.exe`를 직접 빌드하려면:

```bash
pip install -r requirements-desktop.txt pyinstaller
pyinstaller kb_safeguard.spec      # dist/KB세이프가드.exe
```

릴리스 태그(`v1.0.0` 등)를 푸시하면 `.github/workflows/build-desktop.yml`이 Windows·macOS
바이너리를 자동 빌드해 Releases에 올린다.

## 아키텍처 한 줄 요약

```
QR 스캔 → Tier0(화이트리스트/호모글리프/콤보스쿼팅, 모델추론 없음)
        → Tier1(Student ONNX + LightGBM OOF 스태킹, CPU) + 컨포멀 ABSTAIN
        → (deep=True & WARN/ABSTAIN일 때만) Tier2 DNS 심층검증(동기, 1.2s 타임아웃)
```

실측 지연시간(Tier0+1, `deep=False`, 1000건)은 **p50 49.98ms · p95 87.09ms · p99 100.42ms**
— `artifacts/report.md` §7. Tier2를 비동기로 빼는 것은 설계 의도이며 아직 구현하지 않았다
(`check()`가 `tier2_lookup()`을 순차 호출한다).

핵심 설계 결정과 그 근거는 `safe_qr_lens.py` · `train.py` · `complaint_advisor.py` 상단 docstring
및 각 함수 주석에 그대로 남겨두었다 — 코드가 곧 설계 문서가 되도록 했다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `safe_qr_lens.py` | 추론 엔진. `SafeQRLens.check(url, lat, lng)` 단일 진입점 + `TOOL_SPEC`(상위 에이전트 function-calling 스키마). QR 판정 로직 전체가 이 파일 하나에 있다. |
| `train.py` | 학습 파이프라인. 실시간 위협 피드 6종 수집 → 편향 제거 → 시간분할 → Teacher(URL-BPE Transformer, A100) → Student(Char-CNN) 지식증류 → ONNX → LightGBM → 스태킹 → `artifacts/` 저장. |
| `evaluate.py` | `artifacts/report.md` 생성. 참고 논문 baseline 재현, TESSERACT 시간분할/AUT, 저FPR 운영점, 적대적 공격 6종, Ablation, 외부 벤치마크 일반화 평가, 지연시간. |
| `complaint_advisor.py` | **AI 상담 어시스턴트.** `ComplaintAdvisor.advise()` 단일 진입점 — 피해유형 분류 → 한국어 BM25 + ko-sroberta 하이브리드 규정검색 → 골든타임 긴급도 판정 → 액션플랜·근거조문·신청서 초안. LLM 다듬기는 로컬 결과가 항상 우선하는 선택적 장식 계층. |
| `kb_regulations.json` | 상담 어시스턴트가 인용하는 규정 코퍼스. 모든 조문이 `verification.status`를 가지며, 검증 안 된 조문은 노출하지 않는다. |
| `app.py` | Flask API + 데모 UI 서버 (QR 렌즈 + 상담 어시스턴트 공용). |
| `desktop_app.py` | 데스크톱 앱 진입점. Flask를 백그라운드 스레드로 띄우고 PyWebView 네이티브 창에 표시 — 판정 로직은 그대로 재사용(PyInstaller `.exe` 번들 지원). |
| `templates/index.html` | 폰 목업 데모 화면 (외부 CDN 없음 — 오프라인 시연 가능). |
| `templates/advisor.html` | 상담 어시스턴트 대화 UI. 음성 입력은 브라우저 Web Speech API. |
| `mock_data.json` | 은행 가맹점 화이트리스트(목업) / 공식 금융·공공기관 도메인(**실데이터**, 586건, 브랜드 위조 탐지용) / 큐싱 신고 좌표(목업). |
| `data/kisa_phishing_2023.csv` | KISA(한국인터넷진흥원) 공개 2023년 피싱사이트 URL 27,582건(실제 신고일 포함) — 학습 피드 6번째로 사용. |
| `data/dataset_phishing_external.csv` | Mendeley "Web page phishing detection" 공개 벤치마크 11,430건 — 학습에는 쓰지 않고 `evaluate.py`의 외부 일반화 평가 전용. |
| `data/whitelist/`, `data/build_whitelist.py` | `mock_data.json`의 `official_domains`를 만든 원본 CSV(금융사·공공기관 254+591건)와 병합 스크립트. 재현·추가 반영용. |
| `artifacts/` | 학습 산출물. QR 렌즈용 `student.onnx`(~1.7MB) `gbdt.joblib` `ngram_lm.npz` `conformal.npz` `meta.json` `report.md` + 상담용 `ko_tokenizer.json` `reg_index.npz`. |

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
| `GET /` | QR 렌즈 데모 UI |
| `GET /advisor` | 상담 어시스턴트 UI |
| `POST /api/scan` | `{url, lat?, lng?, deep?}` → 판정 결과 (`SafeQRLens.check()` 그대로). `deep` 기본값 **true** |
| `POST /api/chat` | `{session_id, message}` → 상담 한 턴. **LLM 없이 즉시 응답**한다 |
| `POST /api/chat/polish` | 직전 턴의 `case_summary`를 LLM으로 다듬어 교체. 실패·키없음이면 `{"text": null}`(에러 아님) |
| `POST /api/chat/reset` | 세션 초기화 |
| `POST /api/stt` | 서버 STT 어댑터 자리. 기본 `STT_BACKEND=none` → 501 + 브라우저 음성인식 사용 안내 |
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

## 한계

- **정상 도메인의 실제 등록/재확인 날짜를 모른다.** Tranco 상위 도메인에 관측 기간 균등분산
  타임스탬프를 근사로 부여했다 — 진짜 등록일이 아니다. 그 결과 시간분할 테스트셋은 정상보다
  악성이 상대적으로 최근 날짜에 쏠려 있다(자세한 수치는 `report.md` 상단 참고). 실서비스
  스캔 트래픽은 반대로 정상이 압도적으로 많으므로, **accuracy·F1보다 저FPR 운영점(TPR@FPR)이
  실제 배포 성능을 더 정직하게 대변한다.**
- eTLD+1(등록가능도메인) 판정은 Public Suffix List 전체가 아니라 대표적인 다단 접미사만
  하드코딩한 근사치다 (`train.py::registrable_domain`).
- Tier2(심층검증)는 실제 WHOIS API 대신 DNS 해석 가능 여부를 대리 신호로 쓴다 — WARN/ABSTAIN에서만
  호출하는 계층 구조를 증명하기 위한 프로토타입 단순화.
- **Tier2는 아직 비동기가 아니다.** `check()` 안에서 순차 호출되므로 WARN/ABSTAIN + `deep=True`이면
  DNS 조회(최대 1.2초)만큼 응답이 늦어진다. 별도 워커로 빼는 것이 다음 과제.
- 서버측 STT(`/api/stt`)는 어댑터 인터페이스만 있고 구현체가 없다. 음성 입력은 브라우저
  Web Speech API에 의존하므로 Chrome 계열에서만 동작한다.
- **상담 검색은 기본적으로 BM25 단독으로 동작한다.** 하이브리드의 나머지 절반인 임베딩은
  `artifacts/ko_embed.onnx`가 있어야 켜지는데 이 파일은 저장소에 포함되어 있지 않다
  (`/readyz`의 `advisor_embeddings_loaded`로 확인 가능). 켜려면 torch/transformers를 설치하고
  `python3 complaint_advisor.py --build`를 한 번 돌려야 한다. 없어도 답변은 정상 생성된다 —
  설계상 의도된 폴백이다.
- `mock_data.json`의 `official_domains`(브랜드 위조 탐지 대상, 586건)는 금융사·공공기관 공식 도메인 실데이터 기반이나 `merchants`(가맹점 화이트리스트)·`qshing_reports`(신고 DB)는 시연용 목업 데이터다.
