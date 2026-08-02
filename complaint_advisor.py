"""
complaint_advisor.py — KB 세이프가드 AI 상담 어시스턴트

호출 한 번(advise)으로 아래를 전부 반환하는 결정론적 상담 어시스턴트.
자율적으로 행동을 실행하지 않고 안내만 제공하므로 "에이전트"라 부르지 않는다
(§ 계획서 명명 원칙 — 자율 행동이 없으면 챗봇/어시스턴트로 부른다).

  · 코퍼스 로드 및 무결성 검증 (kb_regulations.json)
  · 피해유형 분류 (트리거 규칙)
  · 규정 검색 (한국어 BM25 + ko-sroberta 임베딩 하이브리드, 임베딩 없으면 BM25 단독 폴백)
  · 사실 추출 (송금여부·금액·경과시간) + 골든타임 긴급도 판정
  · 긴급도순 액션플랜 + 근거조문 인용 + 필요서류 + 신청서 초안
  · LLM 문장 다듬기(선택, OpenRouter) — 로컬 결과가 항상 우선하는 장식 계층

웹 UI는 `/advisor`(templates/advisor.html) + `/api/chat`으로 제공된다.
음성 접수는 브라우저 Web Speech API로 동작하며, 서버측 STT(`/api/stt`)는
어댑터 자리만 만들어둔 미구현 상태다(STT_BACKEND=none이면 501 + 브라우저 사용 안내).

빌드(최초 1회, 임베딩 없어도 서비스는 동작함):
  python3 complaint_advisor.py --build         # ko-sroberta → ONNX int8 export + 조문 임베딩 계산

설계 원칙
  1) 조문 원문(text)은 어떤 경우에도 변형하지 않는다. 사용자에게 보여줄 문장은 plain에 따로 둔다.
     → LLM이 나중에 문장을 다듬어도 원문이 오염될 수 없는 구조.
  2) 모든 조문은 verification.status를 갖는다. 검증 안 된 조문을 서비스에 노출하면 안 된다.
  3) 검색 대상 텍스트와 표시 텍스트를 분리한다(retrieval_text). 구어체 민원과 법조문의
     어휘 격차를 태그·유형 시드로 메우기 위함이다.

CLI:
  python3 complaint_advisor.py                    # 코퍼스 점검 + 샘플 민원 검색 데모
  python3 complaint_advisor.py "민원 내용"          # 특정 민원으로 검색
"""
import datetime
import json
import math
import os
import re
import sys
import time
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CORPUS = os.path.join(_HERE, "kb_regulations.json")


# --------------------------------------------------------------------------
# 1. 한국어 토크나이저
# --------------------------------------------------------------------------
# 형태소 분석기(KoNLPy 등)를 쓰지 않는 이유: 배포 의존성(JVM/사전)이 커지고,
# 법령 용어는 미등록어가 많아 오분석이 잦다. 어절에서 조사를 떼어내는 경량 규칙과
# 문자 bigram을 함께 쓰면 짧은 한국어 질의에서 실전 성능이 충분히 나온다.

_JOSA = [
    "에서는", "으로는", "에게서", "이라고", "라고는", "으로써", "으로서",
    "에서", "에게", "께서", "부터", "까지", "보다", "처럼", "만큼", "이나", "라도",
    "으로", "라고", "이며", "이고", "지만",
    "은", "는", "이", "가", "을", "를", "에", "의", "와", "과", "도", "로", "만", "요",
]

_STOP = {
    "그리고", "그런데", "그래서", "하지만", "그냥", "정말", "너무", "아주", "제가", "저는",
    "제", "저", "것", "거", "수", "때", "좀", "안", "못", "잘", "더", "또", "즉",
}


def _strip_josa(token: str) -> str:
    """어절 끝 조사를 1회만 떼어낸다. 2글자 이하 어절은 건드리지 않는다(과절단 방지)."""
    if len(token) <= 2:
        return token
    for j in _JOSA:
        if len(token) > len(j) + 1 and token.endswith(j):
            return token[: -len(j)]
    return token


def tokenize_ko(text: str) -> list:
    """어절(조사 제거) + 한글 문자 bigram을 함께 반환한다.

    bigram을 섞는 이유: '지급정지'/'지급 정지'/'정지시켜'처럼 띄어쓰기·활용이 흔들려도
    부분 일치가 잡힌다. 어절만 쓰면 한국어 BM25는 재현율이 크게 떨어진다.
    """
    text = text.lower()
    words = re.findall(r"[가-힣]+|[a-z]+|\d+", text)

    tokens = []
    for w in words:
        if w in _STOP:
            continue
        stem = _strip_josa(w)
        if stem and stem not in _STOP:
            tokens.append(stem)
        # 한글 어절은 문자 bigram으로도 색인한다.
        if re.fullmatch(r"[가-힣]+", stem) and len(stem) >= 2:
            tokens.extend(stem[i:i + 2] for i in range(len(stem) - 1))
    return tokens


# --------------------------------------------------------------------------
# 2. BM25
# --------------------------------------------------------------------------

class BM25:
    """표준 BM25(Okapi). 코퍼스가 수십~수백 청크 규모라 순수 파이썬으로 충분하다."""

    def __init__(self, docs_tokens: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs_tokens
        self.N = len(docs_tokens)
        self.doc_len = [len(d) for d in docs_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.tf = [Counter(d) for d in docs_tokens]

        df = Counter()
        for d in docs_tokens:
            df.update(set(d))
        # BM25의 표준 IDF. 분모/분자에 0.5를 더해 df가 N에 가까울 때 음수가 되는 것을 완화한다.
        self.idf = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5))
            for t, n in df.items()
        }

    def score(self, query_tokens: list, idx: int) -> float:
        tf, dl = self.tf[idx], self.doc_len[idx]
        s = 0.0
        for t in query_tokens:
            f = tf.get(t)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
        return s

    def search(self, query_tokens: list, top_k: int = 5):
        scored = [(i, self.score(query_tokens, i)) for i in range(self.N)]
        scored = [(i, s) for i, s in scored if s > 0]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]


# --------------------------------------------------------------------------
# 3. 코퍼스
# --------------------------------------------------------------------------

class RegulationCorpus:
    """kb_regulations.json을 로드하고 검색 가능한 형태로 색인한다."""

    def __init__(self, path: str = None, artifacts_dir: str = None):
        self.path = path or DEFAULT_CORPUS
        with open(self.path, encoding="utf-8") as f:
            self.raw = json.load(f)

        # 임베딩 아티팩트가 없으면 embed.ready=False로 조용히 꺼지고 BM25 단독으로 동작한다.
        self.embed = _EmbeddingBundle(artifacts_dir)

        self.meta = self.raw.get("meta", {})
        self.case_types = {c["code"]: c for c in self.raw.get("case_types", [])}
        self.actions = self.raw.get("actions", [])
        self.documents = self.raw.get("documents", {})
        self.contacts = self.raw.get("contacts", [])

        # 조문을 평탄화 — 검색 단위는 '조문 1개'다.
        self.articles = []
        for law in self.raw.get("laws", []):
            for art in law.get("articles", []):
                self.articles.append({
                    **art,
                    "law_id": law["id"],
                    "law_name": law["name"],
                    "law_short": law.get("short_name", law["name"]),
                    "source_url": law.get("source_url"),
                })
        self.by_id = {a["id"]: a for a in self.articles}

        self._build_index()

    def _retrieval_text(self, art: dict) -> str:
        """검색 대상 텍스트. 표시용과 분리한다.

        조문 원문만 색인하면 '돈 뜯겼어요' 같은 구어체 민원이 '피해금 환급' 조문에
        닿지 못한다. 그래서 태그와, 이 조문을 참조하는 피해유형의 시드 문장까지
        색인에 포함해 어휘 격차를 메운다.
        """
        parts = [
            art.get("title", ""),
            art.get("text", ""),
            art.get("plain", ""),           # 쉬운말 설명 — 구어체 어휘의 다리 역할
            " ".join(art.get("tags", [])),
            art.get("law_short", ""),
        ]
        for code in art.get("applies_to", []):
            ct = self.case_types.get(code)
            if ct:
                parts.append(ct["label"])
                parts.extend(ct.get("triggers", []))
                parts.extend(ct.get("seed_texts", []))
        return "\n".join(p for p in parts if p)

    def _build_index(self):
        self._docs_tokens = [tokenize_ko(self._retrieval_text(a)) for a in self.articles]
        self.bm25 = BM25(self._docs_tokens)
        self._idx_by_id = {a["id"]: i for i, a in enumerate(self.articles)}

    # ---- 피해유형 분류 (트리거 규칙; 임베딩은 이후 단계에서 결합) ----
    def classify(self, text: str):
        low = text.lower()
        scores = {}
        for code, ct in self.case_types.items():
            hits = [t for t in ct.get("triggers", []) if t.lower() in low]
            if hits:
                # 긴 트리거일수록 변별력이 높다("금융감독원" > "대출").
                scores[code] = (sum(len(h) for h in hits), hits)
        if not scores:
            return None
        code, (raw, hits) = max(scores.items(), key=lambda kv: kv[1][0])
        total = sum(v[0] for v in scores.values()) or 1
        return {
            "code": code,
            "label": self.case_types[code]["label"],
            "confidence": round(raw / total, 3),
            "matched_triggers": hits,
            "golden_time": self.case_types[code].get("golden_time", False),
            "method": "trigger_rule",
        }

    # ---- 조문 검색 ----
    # 골든타임 사건에서 지급정지 조문을 1순위로 끌어올리는 가산치.
    # BM25 점수 범위(대략 10~45)를 넘어서도록 크게 잡는다 — 아래 도메인 규칙 참고.
    GOLDEN_TIME_BOOST = 100.0

    def _prior(self, art: dict, primary: list, case_golden: bool) -> float:
        """유형별 대표 조문 사전정보.

        도메인 규칙: 전기통신금융사기로 이미 돈이 빠져나간 사건에서 '지급정지'는
        어휘 유사도와 무관하게 항상 1순위다. 사기범이 인출하기 전에 계좌를 잠가야
        환급 재원이 남기 때문이다(통신사기피해환급법 제4조·제10조). 이건 랭킹
        휴리스틱이 아니라 이 모듈이 존재하는 이유이므로, BM25가 뒤집을 수 없게 한다.
        """
        if art["id"] not in primary:
            return 0.0
        bonus = 3.0 - 0.4 * primary.index(art["id"])
        if case_golden and art.get("is_golden_time"):
            bonus += self.GOLDEN_TIME_BOOST
        return bonus

    # BM25 raw score와 비슷한 무게가 되도록 잡은 스케일(관측된 BM25 raw 점수대 ≈ 8~45).
    # 임베딩은 "BM25가 놓친 걸 보완"하는 역할이지 BM25를 뭉개면 안 되므로, 이 값이 BM25
    # 최고점을 압도하지 않는 선에서 고른다.
    EMBED_WEIGHT = 18.0

    def search(self, text: str, top_k: int = 5, case_code: str = None):
        """BM25 어휘 점수 + (있으면) 임베딩 의미 유사도 + 피해유형 사전정보를 결합한다.

        순수 어휘 검색만으로는 민원에 직접 등장하지 않는 핵심 조문(예: 지급정지)이
        밀린다("QR 찍었더니 돈이 나갔어요"에는 '지급정지'라는 말이 없다) — 이건
        _prior()가 보정한다. 임베딩은 그와 별개로, 표기가 전혀 안 겹치지만 의미가
        통하는 조문("대신 결제해달라는 문자" ↔ 메신저피싱)을 끌어올리는 역할이다.
        임베딩 아티팩트가 없으면 embed_used=False로 자동 전환되어 BM25 단독과
        동일하게 동작한다(하위 호환).
        """
        q = tokenize_ko(text)

        embed_used = self.embed.ready
        embed_sim = {}
        if embed_used:
            try:
                qvec = self.embed.encode(text)
                embed_sim = {aid: float(s) for aid, s in zip(self.embed.article_ids, self.embed.similarities(qvec))}
            except Exception:
                embed_used = False

        primary, case_golden = [], False
        if case_code and case_code in self.case_types:
            ct = self.case_types[case_code]
            primary = ct.get("primary_articles", [])
            case_golden = ct.get("golden_time", False)

        def _score(art):
            bm25_s = self.bm25.score(q, self._idx_by_id[art["id"]])
            emb_s = embed_sim.get(art["id"]) if embed_used else None
            emb_contrib = max(emb_s, 0.0) * self.EMBED_WEIGHT if emb_s is not None else 0.0
            bonus = self._prior(art, primary, case_golden)
            return bm25_s, emb_s, bonus, bm25_s + emb_contrib + bonus

        results = []
        for art in self.articles:
            bm25_s, emb_s, bonus, total = _score(art)
            if total <= 0:
                continue
            results.append({"article": art, "bm25": round(bm25_s, 3),
                            "embed": (round(emb_s, 3) if emb_s is not None else None),
                            "prior": round(bonus, 3), "score": round(total, 3)})

        # 대표 조문이 위에서 전부 0점이라 빠졌더라도 후보에는 포함시킨다.
        found = {r["article"]["id"] for r in results}
        for aid in primary:
            if aid not in found and aid in self.by_id:
                art = self.by_id[aid]
                bm25_s, emb_s, bonus, total = _score(art)
                results.append({"article": art, "bm25": round(bm25_s, 3),
                                "embed": (round(emb_s, 3) if emb_s is not None else None),
                                "prior": round(bonus, 3), "score": round(total, 3)})

        results.sort(key=lambda r: -r["score"])
        return results[:top_k]

    # ---- 무결성 점검 ----
    def validate(self):
        """참조 무결성과 검증 상태를 확인한다. 코퍼스를 손으로 관리하므로 필수."""
        problems, warnings = [], []

        for art in self.articles:
            for code in art.get("applies_to", []):
                if code not in self.case_types:
                    problems.append(f"조문 {art['id']}: 알 수 없는 case_type '{code}'")
            if art.get("verification", {}).get("status") != "verified":
                warnings.append(art["id"])

        for code, ct in self.case_types.items():
            for aid in ct.get("primary_articles", []):
                if aid not in self.by_id:
                    problems.append(f"피해유형 {code}: 알 수 없는 조문 '{aid}'")

        for act in self.actions:
            if act.get("basis_article") and act["basis_article"] not in self.by_id:
                problems.append(f"액션 {act['id']}: 알 수 없는 근거조문 '{act['basis_article']}'")
            for code in act.get("applies_to", []):
                if code not in self.case_types:
                    problems.append(f"액션 {act['id']}: 알 수 없는 case_type '{code}'")

        for code in self.case_types:
            if code not in self.documents:
                problems.append(f"피해유형 {code}: documents 항목 누락")

        return {"problems": problems, "unverified": warnings}


# --------------------------------------------------------------------------
# 4. 임베딩 하이브리드 검색 (선택) — ko-sroberta → ONNX int8
# --------------------------------------------------------------------------
# BM25는 표기가 겹치는 어휘만 잡는다. "누가 돈 대신 내달래서 보냈어요"처럼 '메신저피싱'
# 이라는 단어가 전혀 없는 민원은 어휘 검색만으로 한계가 뚜렷하다. 문장 임베딩으로
# 의미 유사도를 더해 이 틈을 메운다.
#
# artifacts/{ko_embed.onnx, ko_tokenizer.json, reg_index.npz} 가 없으면 자동으로
# BM25 단독으로 폴백한다(safe_qr_lens._ModelBundle과 동일한 설계) — 임베딩은
# 검색 품질을 개선하는 계층이지, 없으면 죽는 필수 경로가 아니다.

EMBED_MODEL_ID = "jhgan/ko-sroberta-multitask"
EMBED_MAX_SEQ_LEN = 128  # 모델 sentence_bert_config.json 기준
ARTIFACTS_DIR = os.path.join(_HERE, "artifacts")


def _mean_pool(token_embeddings, attention_mask):
    """토큰별 임베딩을 attention_mask로 마스킹해 평균낸다(ko-sroberta의 공식 pooling 방식:
    1_Pooling/config.json의 pooling_mode_mean_tokens=True)."""
    import numpy as np
    mask = np.asarray(attention_mask, dtype=np.float32)[:, None]
    summed = (np.asarray(token_embeddings) * mask).sum(axis=0)
    count = max(mask.sum(), 1e-9)
    return summed / count


class _EmbeddingBundle:
    """artifacts/ 의 임베딩 모델을 로드한다. 하나라도 없거나 로드 실패하면 ready=False로
    조용히 꺼진다 — 호출부는 이 상태를 확인해 BM25 단독으로 계속 동작해야 한다."""

    def __init__(self, artifacts_dir: str = None):
        self.artifacts_dir = artifacts_dir or ARTIFACTS_DIR
        self.session = None
        self.tokenizer = None
        self.article_ids = None
        self.vectors = None
        self._load()

    def _p(self, name):
        return os.path.join(self.artifacts_dir, name)

    def _load(self):
        tok_path, onnx_path, idx_path = self._p("ko_tokenizer.json"), self._p("ko_embed.onnx"), self._p("reg_index.npz")
        if not (os.path.exists(tok_path) and os.path.exists(onnx_path) and os.path.exists(idx_path)):
            return
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(tok_path)
            self.tokenizer.enable_truncation(max_length=EMBED_MAX_SEQ_LEN)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            data = np.load(idx_path, allow_pickle=True)
            self.article_ids = list(data["article_ids"])
            self.vectors = data["vectors"]  # (N, D), 이미 L2 정규화됨
        except Exception:
            self.session = None

    @property
    def ready(self) -> bool:
        return self.session is not None and self.vectors is not None

    def encode(self, text: str):
        """문장 하나를 정규화된 임베딩 벡터로 변환한다."""
        import numpy as np
        enc = self.tokenizer.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        out = self.session.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
        vec = _mean_pool(out[0], enc.attention_mask)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def similarities(self, query_vec):
        """전 조문에 대한 코사인 유사도. 벡터가 이미 정규화돼 있어 내적이 곧 코사인이다."""
        return self.vectors @ query_vec  # (N,)


def build_embeddings(artifacts_dir: str = None, quantize: bool = True):
    """ko-sroberta를 내려받아 ONNX(int8)로 export하고, 코퍼스 조문 임베딩을 사전계산한다.

    1회성 오프라인 빌드 스텝이다 — CPU로도 수 분 내 끝나므로 A100이 필요 없다.
    torch·transformers는 이 함수 안에서만 쓰이고, 배포 이미지에는 들어가지 않는다
    (배포는 여기서 만든 ko_embed.onnx + ko_tokenizer.json만 필요).
    """
    artifacts_dir = artifacts_dir or ARTIFACTS_DIR
    os.makedirs(artifacts_dir, exist_ok=True)

    print(f"[1/4] {EMBED_MODEL_ID} 다운로드/로드 중...")
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_ID)
    base_model = AutoModel.from_pretrained(EMBED_MODEL_ID)
    base_model.eval()

    class _Wrapper(torch.nn.Module):
        """HF 모델은 ModelOutput(dict형)을 반환해 torch.onnx.export가 바로 못 받는다.
        last_hidden_state 텐서 하나만 뽑아 반환하는 얇은 래퍼로 감싼다."""

        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, input_ids, attention_mask):
            return self.base(input_ids=input_ids, attention_mask=attention_mask, return_dict=False)[0]

    wrapped = _Wrapper(base_model)

    print("[2/4] ONNX로 내보내는 중...")
    dummy = tokenizer("문장 임베딩 export를 위한 더미 입력입니다", return_tensors="pt",
                      padding="max_length", truncation=True, max_length=EMBED_MAX_SEQ_LEN)
    fp32_path = os.path.join(artifacts_dir, "_ko_embed_fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(
            wrapped, (dummy["input_ids"], dummy["attention_mask"]), fp32_path,
            input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                          "attention_mask": {0: "batch", 1: "seq"},
                          "last_hidden_state": {0: "batch", 1: "seq"}},
            opset_version=14,
        )

    onnx_path = os.path.join(artifacts_dir, "ko_embed.onnx")
    if quantize:
        print("[3/4] int8 동적 양자화 중...")
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp32_path, onnx_path, weight_type=QuantType.QInt8)
        os.remove(fp32_path)
    else:
        os.rename(fp32_path, onnx_path)
    print(f"    ko_embed.onnx: {os.path.getsize(onnx_path) / 1e6:.1f} MB")

    tok_path = os.path.join(artifacts_dir, "ko_tokenizer.json")
    tokenizer.backend_tokenizer.save(tok_path)  # 순수 tokenizers 포맷 — 배포 시 transformers 불필요

    print("[4/4] 규정 코퍼스 임베딩 계산 중...")
    # 아직 reg_index.npz가 없어 _EmbeddingBundle(3개 파일 모두 요구)로는 못 불러온다.
    # 방금 만든 onnx/tokenizer만으로 직접 인코딩해 그 파일을 먼저 만든 뒤,
    # 맨 끝에서 정식 _EmbeddingBundle로 다시 로드해 전체 경로를 자체 검증한다.
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    tok.enable_truncation(max_length=EMBED_MAX_SEQ_LEN)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def _encode(text):
        enc = tok.encode(text)
        ids_ = np.array([enc.ids], dtype=np.int64)
        mask_ = np.array([enc.attention_mask], dtype=np.int64)
        out = sess.run(["last_hidden_state"], {"input_ids": ids_, "attention_mask": mask_})[0]
        vec = _mean_pool(out[0], enc.attention_mask)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    corpus = RegulationCorpus(artifacts_dir=artifacts_dir)  # embed 아직 미완성이라 이 인스턴스는 BM25 단독으로 뜬다
    ids = [a["id"] for a in corpus.articles]
    vecs = np.stack([_encode(corpus._retrieval_text(a)) for a in corpus.articles]).astype(np.float32)
    np.savez(os.path.join(artifacts_dir, "reg_index.npz"), article_ids=np.array(ids), vectors=vecs)
    print(f"    조문 {len(ids)}개 임베딩 저장 완료 (dim={vecs.shape[1]})")

    bundle = _EmbeddingBundle(artifacts_dir)  # 이제 3개 파일이 모두 있으니 정식 경로로 재검증
    if not bundle.ready:
        raise RuntimeError("생성한 임베딩 아티팩트 재로드 실패 — artifacts/ko_embed.onnx, ko_tokenizer.json, reg_index.npz 확인 필요")
    print(f"\n완료 → {artifacts_dir}")
    return artifacts_dir


# --------------------------------------------------------------------------
# 5. 민원 사실 추출 — 송금여부 · 금액 · 경과시간
# --------------------------------------------------------------------------
# 정교한 개체명 인식기를 쓰지 않는다. 실제 민원 문장이 짧고 패턴이 뻔하며("320만원이
# 빠져나갔어요", "10분 전에"), 여기서 틀리면 사용자가 바로 알아채고 다시 말하면 되는
# 보조 정보일 뿐이다 — 오탐의 비용이 조문 오인용보다 훨씬 낮다.

_TRANSFER_POS = ["송금", "이체", "보냈", "빠져나갔", "빠져나가", "출금", "결제됐",
                  "결제 됐", "입금했", "인출", "이체했", "송금했", "보내줬", "결제되"]
_TRANSFER_NEG = ["안 보냈", "아직 안", "보내지 않았", "이체 안", "송금 안",
                  "하지 않았", "보내진 않았", "누르진 않았"]


def _detect_transferred(text: str):
    """송금/이체 발생 여부. 판단 불가면 None(불명) — 호출부가 보수적으로 처리한다."""
    if any(n in text for n in _TRANSFER_NEG):
        return False
    if any(p in text for p in _TRANSFER_POS):
        return True
    return None


# "320만원", "1억원", "3천만원", "500,000원" 형태를 원 단위 정수로 변환한다.
# 순한글 숫자("삼백이십만원")는 캐주얼 민원에서 드물어 지원하지 않는다.
_AMOUNT_RE = re.compile(
    r"(?P<eok>\d[\d,]*)\s*억\s*(?:(?P<eok_man>\d[\d,]*)\s*만)?\s*원"
    r"|(?P<cman>\d[\d,]*)\s*천\s*(?:(?P<cman_man>\d[\d,]*)\s*)?만\s*원"
    r"|(?P<man>\d[\d,]*)\s*만\s*원"
    r"|(?P<cheon>\d[\d,]*)\s*천\s*원"
    r"|(?P<raw>\d[\d,]{3,})\s*원"
)


def _parse_amount_won(text: str):
    m = _AMOUNT_RE.search(text)
    if not m:
        return None
    g = m.groupdict()

    def n(key):
        v = g.get(key)
        return int(v.replace(",", "")) if v else 0

    if g["eok"] is not None:
        return n("eok") * 100_000_000 + n("eok_man") * 10_000
    if g["cman"] is not None:
        return n("cman") * 10_000_000 + n("cman_man") * 10_000
    if g["man"] is not None:
        return n("man") * 10_000
    if g["cheon"] is not None:
        return n("cheon") * 1_000
    if g["raw"] is not None:
        return n("raw")
    return None


_CHANNEL_KEYWORDS = [
    ("계좌이체", ["계좌이체", "무통장", "이체"]),
    ("간편송금", ["카카오페이", "토스", "간편송금"]),
    ("카드결제", ["카드", "결제", "승인"]),
    ("현금전달/인출", ["현금", "atm", "인출기"]),
]


def _detect_channel(text: str):
    low = text.lower()
    for label, kws in _CHANNEL_KEYWORDS:
        if any(k.lower() in low for k in kws):
            return label
    return None


def extract_facts(text: str) -> dict:
    return {
        "transferred": _detect_transferred(text),
        "amount": _parse_amount_won(text),
        "channel": _detect_channel(text),
    }


# ---- 골든타임 시계 ----
# "언제까지 해야 한다"는 고정 시한이 없다 — 지급정지는 사기범이 실제로 인출하기
# 전이면 언제든 유효하다. 그래서 window_min은 항상 None이고, elapsed_min은
# "얼마나 급한 상황인지"를 사용자가 체감하게 하는 용도로만 쓴다.

_ELAPSED_PATTERNS = [
    (re.compile(r"(\d+)\s*분\s*전"), lambda m: int(m.group(1))),
    (re.compile(r"(\d+)\s*시간\s*전"), lambda m: int(m.group(1)) * 60),
    (re.compile(r"(\d+)\s*일\s*전"), lambda m: int(m.group(1)) * 1440),
    (re.compile(r"방금|막\s|지금\s*막|조금\s*전|금방"), lambda m: 2),
    (re.compile(r"어제|하루\s*전"), lambda m: 1440),
    (re.compile(r"그저께|이틀\s*전"), lambda m: 2880),
    (re.compile(r"지난\s*주|일주일\s*전"), lambda m: 10080),
]


def _parse_elapsed_from_text(text: str):
    for pat, fn in _ELAPSED_PATTERNS:
        m = pat.search(text)
        if m:
            return fn(m)
    return None


def resolve_elapsed_minutes(text: str, occurred_at=None):
    """occurred_at(명시값)을 우선하고, 없으면 텍스트에서 상대시간 표현을 추출한다.

    occurred_at은 ISO8601 문자열 / "N분"·"N시간"·"N일" 문자열 / 분 단위 숫자를 받는다.
    """
    if occurred_at is None:
        return _parse_elapsed_from_text(text)
    if isinstance(occurred_at, (int, float)):
        return int(occurred_at)
    if isinstance(occurred_at, str):
        s = occurred_at.strip()
        m = re.match(r"^(\d+)\s*(분|시간|일)?$", s)
        if m:
            unit = m.group(2) or "분"
            return int(m.group(1)) * {"분": 1, "시간": 60, "일": 1440}[unit]
        try:
            dt = datetime.datetime.fromisoformat(s)
            now = datetime.datetime.now(dt.tzinfo) if dt.tzinfo else datetime.datetime.now()
            return max(0, int((now - dt).total_seconds() // 60))
        except ValueError:
            return _parse_elapsed_from_text(text)
    return None


def determine_urgency(case: dict, facts: dict) -> str:
    """골든타임 유형 + 실제 송금 여부의 조합으로 긴급도를 정한다.

    송금이 불명(None)인 경우 HIGH로 보수적 처리한다 — CRITICAL로 과잉경보하지
    않되, "아직 안 보냈다"는 확실한 부정이 없는 한 안심시키지도 않는다.
    """
    if not case:
        return "NORMAL"
    golden = case.get("golden_time", False)
    transferred = facts.get("transferred")
    if golden and transferred is True:
        return "CRITICAL"
    if golden or transferred is True:
        return "HIGH"
    return "NORMAL"


def golden_time_info(elapsed_min, urgency: str) -> dict:
    if urgency == "CRITICAL":
        if elapsed_min is not None:
            msg = (f"송금 후 약 {elapsed_min}분이 지났습니다. 사기범이 인출하기 전인 "
                   "지금이 가장 중요한 시점입니다 — 즉시 지급정지부터 신청하세요.")
        else:
            msg = "지금이 가장 중요한 시점입니다. 사기범이 인출하기 전에 즉시 지급정지부터 신청하세요."
    elif urgency == "HIGH":
        msg = "피해가 의심되는 상황입니다. 아래 안내된 조치를 신속히 진행해주세요."
    else:
        msg = "아래 안내해드리는 절차를 순서대로 진행해주세요."
    return {"elapsed_min": elapsed_min, "window_min": None, "message": msg}


# --------------------------------------------------------------------------
# 6. ComplaintAdvisor — 단일 진입점
# --------------------------------------------------------------------------

class ComplaintAdvisor:
    def __init__(self, corpus_path: str = None):
        self.corpus = RegulationCorpus(corpus_path)

    def advise(self, text: str, occurred_at=None, transferred: bool = None) -> dict:
        """민원 텍스트 하나로 분류·검색·긴급도·액션플랜·초안까지 전부 반환한다.

        LLM을 호출하지 않는다(항상 로컬, 항상 빠름) — "즉시 표시 후 교체" 패턴에서
        먼저 화면에 뜨는 쪽이다. 문장을 다듬으려면 이 결과를 build_llm_prompt()에
        넣어 polish_with_llm()을 별도로 호출한다.
        """
        t0 = time.perf_counter()

        cls = self.corpus.classify(text)
        case_code = cls["code"] if cls else None
        case = self.corpus.case_types.get(case_code) if case_code else None

        facts = extract_facts(text)
        if transferred is not None:  # 명시적 입력이 텍스트 추출보다 우선
            facts["transferred"] = transferred
        elapsed_min = resolve_elapsed_minutes(text, occurred_at)

        urgency = determine_urgency(case, facts)
        gt = golden_time_info(elapsed_min, urgency)

        search_hits = self.corpus.search(text, top_k=5, case_code=case_code)
        regulations = [{
            "article_id": r["article"]["id"], "law": r["article"]["law_short"],
            "article_no": r["article"]["article_no"], "title": r["article"]["title"],
            "text": r["article"]["text"], "score": r["score"],
            "verification_status": r["article"]["verification"]["status"],
        } for r in search_hits]

        actions = self._build_actions(case_code, case, facts)
        documents = self.corpus.documents.get(case_code, []) if case_code else []
        draft = self._build_draft(text, cls, facts, elapsed_min, actions)

        result = {
            "case_type": cls,
            "urgency": urgency,
            "golden_time": gt,
            "facts": facts,
            "actions": actions,
            "regulations": regulations,
            "documents": documents,
            "contacts": self.corpus.contacts,
            "draft": draft,
            "disclaimer": self.corpus.meta.get("disclaimer", ""),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        result["ui"] = self._build_ui(result)
        return result

    def _build_actions(self, case_code, case, facts):
        """긴급도(urgency 필드, 낮을수록 급함)로 정렬하고, 근거조문을 인용한다.

        송금 전이 확실하면(facts.transferred is False) 지급정지보다 앞서
        "추가 송금·정보제공 금지"를 1순위로 얹는다 — 아직 벌어지지 않은 피해를
        막는 것이 이미 벌어진 피해를 되돌리는 것보다 언제나 우선이다.
        """
        out, order = [], 1
        if case and case.get("golden_time") and facts.get("transferred") is False:
            out.append({
                "order": order, "title": "추가 송금·정보제공 절대 금지",
                "how": "지금 전화·문자를 받고 있다면 즉시 끊고, 어떤 경우에도 추가 송금이나 "
                       "인증번호·계좌 비밀번호를 알려주지 마세요.",
                "deadline": "즉시", "note": "정상적인 금융기관·수사기관은 전화로 송금이나 인증번호를 요구하지 않습니다.",
                "basis": None,
            })
            order += 1

        acts = [a for a in self.corpus.actions if case_code in a.get("applies_to", [])] if case_code else []
        for a in sorted(acts, key=lambda a: a["urgency"]):
            art = self.corpus.by_id.get(a.get("basis_article"))
            basis = None
            if art:
                basis = {
                    "article_id": art["id"], "law": art["law_short"],
                    "article_no": art["article_no"], "title": art["title"],
                    "text": art["text"], "verification_status": art["verification"]["status"],
                }
            out.append({"order": order, "title": a["title"], "how": a["how"],
                        "deadline": a["deadline"], "note": a.get("note", ""), "basis": basis})
            order += 1
        return out

    def _build_draft(self, text, cls, facts, elapsed_min, actions):
        lines = ["[피해구제 신청서 초안 — 실제 제출 전 은행 안내에 따라 보완 필요]", ""]
        lines.append(f"■ 피해 유형: {cls['label'] if cls else '(분류 필요 — 상담원 확인 요청)'}")
        lines.append(f"■ 피해 경위(신청인 진술): {text.strip()}")
        if facts.get("amount"):
            lines.append(f"■ 피해 금액: 약 {facts['amount']:,}원 (신청인 진술 기준, 확인 필요)")
        if facts.get("channel"):
            lines.append(f"■ 이체 수단: {facts['channel']}")
        if elapsed_min is not None:
            lines.append(f"■ 피해 인지 후 경과: 약 {elapsed_min}분")
        primary_basis = next((a["basis"] for a in actions if a.get("basis")), None)
        if primary_basis:
            lines.append(f"■ 신청 근거: {primary_basis['law']} {primary_basis['article_no']}({primary_basis['title']})")
        lines += [
            "",
            "* 본 초안은 자동 생성된 참고용 문서이며, 정확한 신청서 양식과 절차는",
            "  은행 영업점 또는 콜센터(1588-9999) 안내에 따라 진행해주세요.",
        ]
        return "\n".join(lines)

    def _build_ui(self, result):
        urgency = result["urgency"]
        color = {"CRITICAL": "red", "HIGH": "orange", "NORMAL": "blue"}[urgency]
        icon = {"CRITICAL": "🚨", "HIGH": "⚠️", "NORMAL": "🛡️"}[urgency]
        headline = {
            "CRITICAL": "지금 바로 조치가 필요합니다",
            "HIGH": "빠르게 조치해주세요",
            "NORMAL": "안내해드린 절차를 확인해주세요",
        }[urgency]
        top = result["actions"][0]["title"] if result["actions"] else None
        body = f"1순위 조치: {top}" if top else result["golden_time"]["message"]
        return {"color": color, "icon": icon, "headline": headline, "body": body,
                "golden_time_message": result["golden_time"]["message"]}

    def build_llm_prompt(self, result: dict) -> str:
        """advise() 결과에서 '이미 확정된 문장'만 뽑아 polish_with_llm 입력으로 만든다.

        원문 조문 text가 아니라 plain/제목/조치 요약만 넣는다 — LLM 프롬프트에
        원문 그대로를 실으면 LLM이 원문을 '다시 쓰려는' 유혹을 받는다. 다듬을
        재료는 이미 사람이 읽기 쉬운 형태로만 주고, 원문 자체는 화면에 별도로
        그대로 노출한다.
        """
        lines = []
        if result["case_type"]:
            lines.append(f"- 피해유형: {result['case_type']['label']}")
        lines.append(f"- 긴급도: {result['urgency']} — {result['golden_time']['message']}")
        for a in result["actions"][:3]:
            basis = f" (근거: {a['basis']['law']} {a['basis']['article_no']})" if a.get("basis") else ""
            lines.append(f"- {a['order']}순위 조치: {a['title']} — {a['how']}{basis}")
        lines.append(f"- 고지: {result['disclaimer']}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# 6b. ChatSession — 멀티턴 대화 상태
# --------------------------------------------------------------------------
# advise()는 매번 독립적인 한 방 호출이다. 실사용에서는 "320만원이요"처럼 사실이
# 나중에 한마디씩 추가되거나, "서류는 뭐가 필요해요?"처럼 이미 나온 안내를 다시
# 물어보는 식으로 대화가 이어진다. ChatSession은 advise()를 감싸서
#   1) 턴마다 사실(facts)을 누적하고 — 한번 알아낸 건 잊지 않는다
#   2) 후속 질문을 감지해 이미 계산된 advise() 결과에서 해당 부분만 잘라 답하고
#      (재분류·재검색을 다시 하지 않는다 — 같은 사건에 대해 매번 새로 판단하면
#      대화가 아니라 매번 처음 보는 사람 취급이 된다)
#   3) 새 사실이 들어오면 그때만 advise()를 다시 돌린다.
# 여기서도 원칙은 동일하다 — LLM은 몰라도, 정해진 응답(reply_text)은 항상
# 로컬에서 먼저 확정되고 화면에 뜬다. 다듬기는 그 다음이다.

_FOLLOWUP_INTENTS = {
    "documents": ["서류", "준비물", "뭘 준비", "필요한 게", "챙길", "가져가"],
    "draft": ["초안", "신청서", "양식 좀", "작성해", "써줘"],
    "contacts": ["연락처", "전화번호", "어디로 가", "누구한테", "어디 가야", "번호 알려"],
    "regulations": ["조문", "근거", "법에", "법적으로", "왜 그런", "무슨 법"],
    "more_actions": ["다음은", "그다음", "또 뭐", "이후에는", "그리고 나서", "그 다음엔"],
    "repeat": ["다시 말해", "한번 더", "뭐라고 했", "요약해"],
}


def _detect_followup_intent(message: str):
    low = message.lower()
    for intent, kws in _FOLLOWUP_INTENTS.items():
        if any(k in low for k in kws):
            return intent
    return None


_CHAT_SYSTEM_PROMPT = (
    "당신은 금융사기 피해 상담 챗봇입니다. 사용자의 질문에 대해 아래 '확정된 정보'에 "
    "있는 내용만 근거로 답하세요. 확정된 정보에 없는 사실·법조문·금액·절차를 "
    "새로 만들지 마세요. 모르는 내용이면 모른다고 솔직히 답하고 상담원 연결을 권하세요. "
    "짧고 자연스러운 대화체로, 한 번에 한 호흡 분량만 답하세요."
)


class ChatSession:
    """세션 하나 = 대화 하나. 서버 프로세스 메모리에 상주한다(프로토타입 한계 —
    §app.py 주석 참고. 실서비스라면 Redis 등 외부 세션 저장소로 교체한다)."""

    def __init__(self, advisor: "ComplaintAdvisor"):
        self.advisor = advisor
        self.text_history: list = []
        self.facts = {"transferred": None, "amount": None, "channel": None}
        self.occurred_at = None
        self.last_advice: dict = None
        self.shown_action_count = 0

    def _merge_facts(self, new_facts: dict):
        for k, v in new_facts.items():
            if v is not None:
                self.facts[k] = v

    def turn(self, message: str) -> dict:
        """메시지 하나를 처리해 {"reply_text", "render", "data", "polishable"}를 반환한다.

        render: 프론트가 어떤 카드로 그릴지 힌트. "text"면 말풍선 텍스트만 있으면 된다.
        polishable: reply_text를 LLM으로 다듬는 2차 호출을 해도 되는지(이미 LLM이
        만든 답변이면 다시 다듬을 필요 없다).
        """
        message = message.strip()
        self.text_history.append(message)
        combined_text = " ".join(self.text_history)

        new_facts = extract_facts(message)
        fact_updated = any(v is not None for v in new_facts.values())
        self._merge_facts(new_facts)

        is_first_turn = self.last_advice is None
        intent = None if is_first_turn else _detect_followup_intent(message)

        if is_first_turn or (fact_updated and not intent):
            self.last_advice = self.advisor.advise(
                combined_text, occurred_at=self.occurred_at, transferred=self.facts.get("transferred"))
            self.shown_action_count = min(1, len(self.last_advice["actions"]))
            reply_text = self._render_case_summary(prefix=None if is_first_turn else "말씀해주신 내용 반영했습니다.")
            return {"reply_text": reply_text, "render": "case_summary", "data": self.last_advice, "polishable": True}

        if intent:
            reply_text, render, data = self._answer_intent(intent)
            return {"reply_text": reply_text, "render": render, "data": data, "polishable": False}

        # 알려진 의도가 아닌 열린 질문 — LLM이 있으면 확정된 정보 안에서 답하게 하고,
        # 없으면 상투적이지만 안전한 폴백으로 대화를 끊지 않는다.
        polished = polish_with_llm(self._build_followup_prompt(message), system_prompt=_CHAT_SYSTEM_PROMPT)
        if polished:
            return {"reply_text": polished["text"], "render": "text", "data": None, "polishable": False}
        return {
            "reply_text": "궁금하신 점을 조금 더 구체적으로 말씀해주시면 안내해드릴게요. "
                          "'다음 조치', '필요서류', '신청서 초안', '연락처', '근거 법령' 중에 골라 물어보셔도 됩니다.",
            "render": "text", "data": None, "polishable": False,
        }

    def _render_case_summary(self, prefix: str = None) -> str:
        a = self.last_advice
        lines = [prefix] if prefix else []
        lines.append(f"{a['case_type']['label']} 상황이시군요." if a["case_type"] else "말씀해주신 내용을 확인했어요.")
        lines.append(a["golden_time"]["message"])
        if a["actions"]:
            top = a["actions"][0]
            basis = f" ({top['basis']['law']} {top['basis']['article_no']})" if top.get("basis") else ""
            lines.append(f"가장 먼저: {top['title']} — {top['how']}{basis}")
        lines.append("다음 조치·필요서류·신청서 초안·연락처가 궁금하시면 편하게 물어보세요.")
        return "\n\n".join(l for l in lines if l)

    def _answer_intent(self, intent: str):
        a = self.last_advice
        if intent == "documents":
            text = "필요한 서류는 이렇습니다:\n" + "\n".join(f"· {d}" for d in a["documents"])
            return text, "documents", a["documents"]
        if intent == "draft":
            return "신청서 초안을 준비했어요:\n\n" + a["draft"], "draft", a["draft"]
        if intent == "contacts":
            lines = [f"· {c['name']}" + (f" {c['number']}" if c["number"] else "") +
                    (f" — {c['note']}" if c["note"] else "") for c in a["contacts"]]
            return "도움받으실 수 있는 곳입니다:\n" + "\n".join(lines), "contacts", a["contacts"]
        if intent == "regulations":
            lines = [f"· {r['law']} {r['article_no']}({r['title']})" for r in a["regulations"][:3]]
            return "관련 근거 조문입니다:\n" + "\n".join(lines), "regulations", a["regulations"][:3]
        if intent == "more_actions":
            remaining = a["actions"][self.shown_action_count:]
            if not remaining:
                return "안내해드린 조치가 전부예요. 다른 게 궁금하시면 말씀해주세요.", "text", None
            self.shown_action_count = len(a["actions"])
            text = "\n".join(f"{x['order']}. {x['title']} — {x['how']}" for x in remaining)
            return text, "actions", remaining
        if intent == "repeat":
            return self._render_case_summary(), "case_summary", a
        return "다시 한번 말씀해주시겠어요?", "text", None

    def _build_followup_prompt(self, question: str) -> str:
        a = self.last_advice
        lines = [f"사용자 질문: {question}", "", "확정된 정보(이 안에서만 답변):"]
        if a["case_type"]:
            lines.append(f"- 피해유형: {a['case_type']['label']}")
        for act in a["actions"][:4]:
            basis = f" (근거: {act['basis']['law']} {act['basis']['article_no']})" if act.get("basis") else ""
            lines.append(f"- {act['order']}순위 조치: {act['title']} — {act['how']}{basis}")
        lines.append(f"- 필요서류: {', '.join(a['documents']) or '없음'}")
        lines.append(f"- 고지: {a['disclaimer']}")
        return "\n".join(lines)


TOOL_SPEC = {
    "name": "complaint_advisor_advise",
    "description": (
        "금융사기·불완전판매 등 피해 민원 텍스트를 입력받아 피해유형을 분류하고, "
        "근거 법령 원문과 긴급도순 대응 액션플랜, 필요서류, 피해구제 신청서 초안을 "
        "반환하는 결정론적 상담 어시스턴트. safe_qr_lens와 달리 자율적으로 행동을 "
        "실행하지 않으며 안내 정보만 반환한다."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "민원/피해 상황 설명 텍스트"},
            "occurred_at": {"type": "string",
                            "description": "사고 발생 시각(ISO8601) 또는 'N분'·'N시간' 형태 (선택)"},
            "transferred": {"type": "boolean",
                            "description": "실제 송금·이체 발생 여부를 명시(선택). 생략 시 텍스트에서 자동 추출"},
        },
        "required": ["text"],
    },
}


def get_advisor(corpus_path: str = None):
    """상위 시스템이 `from complaint_advisor import get_advisor, TOOL_SPEC` 로 바로 등록."""
    engine = ComplaintAdvisor(corpus_path=corpus_path)

    def _tool(text: str, occurred_at=None, transferred: bool = None):
        return engine.advise(text, occurred_at=occurred_at, transferred=transferred)

    return _tool


# --------------------------------------------------------------------------
# 7. 조문 원문 검증 — 국가법령정보센터 OPEN API
# --------------------------------------------------------------------------
# 손으로 쓴 조문 초안은 반드시 공식 원문으로 대체해야 한다. 금융·법률 도메인에서
# 조문을 잘못 인용하면 서비스 전체의 신뢰가 무너지기 때문이다.
#
# OC 키: open.law.go.kr 가입 후 발급(무료). 가입 이메일의 '@' 앞부분이 그대로 OC 값이다.
#   .env 에 LAW_API_OC=... 로 두거나 환경변수로 넘긴다.
# 주의: type=JSON은 빈 응답({})을 반환한다. XML만 정상 동작한다.

LAW_SEARCH_URL = "https://www.law.go.kr/DRF/lawSearch.do"
LAW_SERVICE_URL = "https://www.law.go.kr/DRF/lawService.do"


def _load_dotenv(path=None):
    """의존성 추가 없이 .env를 읽는다(python-dotenv 불필요).

    키 이름은 원본과 대문자 형태를 모두 등록한다. 리눅스 환경변수는 대소문자를
    구분하므로, .env에 `openrouter_api_key=`로 적어도 코드가 기대하는
    `OPENROUTER_API_KEY`로 읽히게 하기 위함이다.
    """
    path = path or os.path.join(_HERE, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip("'\"")
            if not v:
                continue
            os.environ.setdefault(k, v)
            os.environ.setdefault(k.upper(), v)


def _api_get(url: str, params: dict, timeout: int = 25):
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET
    full = url + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(full, timeout=timeout) as r:
        return ET.fromstring(r.read())


def resolve_mst(oc: str, law_name: str, law_kind: str = "법률"):
    """법령명으로 법령일련번호(MST)를 찾는다.

    '전자금융거래법'을 검색하면 시행령까지 함께 나오므로, 법령구분과 이름
    완전일치로 걸러야 엉뚱한 문서를 가져오지 않는다.
    """
    x = _api_get(LAW_SEARCH_URL, {"OC": oc, "target": "law", "type": "XML",
                                  "query": law_name, "display": 20})
    for law in x.findall("law"):
        if ((law.findtext("법령명한글") or "").strip() == law_name
                and (law.findtext("법령구분명") or "").strip() == law_kind
                and (law.findtext("현행연혁코드") or "").strip() == "현행"):
            return law.findtext("법령일련번호")
    return None


def fetch_articles(oc: str, mst: str):
    """법령 본문을 받아 {(조문번호, 가지번호): {...}} 로 반환한다.

    가지번호를 키에 반드시 포함해야 한다. '제2조'와 '제2조의2'~'제2조의7'은
    조문번호가 모두 2이고 조문가지번호로만 구분되므로, 번호만으로 키를 만들면
    앞선 조문이 조용히 덮어써진다(실제로 이 버그로 제2조 '정의'가 사라졌었다).
    가지번호가 없는 본조는 None을 키로 쓴다.
    """
    x = _api_get(LAW_SERVICE_URL, {"OC": oc, "target": "law", "MST": mst, "type": "XML"})
    out = {}
    for unit in x.iter("조문단위"):
        if (unit.findtext("조문여부") or "").strip() != "조문":
            continue
        try:
            num = int((unit.findtext("조문번호") or "").strip())
        except ValueError:
            continue
        branch = (unit.findtext("조문가지번호") or "").strip()
        branch = int(branch) if branch else None

        title = (unit.findtext("조문제목") or "").strip()
        head = (unit.findtext("조문내용") or "").strip()

        paragraphs, parts = {}, []
        for hang in unit.findall("항"):
            hno = (hang.findtext("항번호") or "").strip()
            htxt = (hang.findtext("항내용") or "").strip()
            sub = [(ho.findtext("호내용") or "").strip() for ho in hang.findall("호")]
            body = " ".join([htxt] + [s for s in sub if s]).strip()
            if body:
                paragraphs[hno] = body
                parts.append(body)

        # 항이 없는 조문은 조문내용 자체가 본문이다(제목 줄 제외).
        if not parts and head:
            body = re.sub(r"^제\d+조(의\d+)?(\([^)]*\))?\s*", "", head).strip()
            if body:
                parts.append(body)

        out[(num, branch)] = {"title": title, "paragraphs": paragraphs,
                              "text": re.sub(r"\s+", " ", " ".join(parts)).strip()}
    return out


def _norm(s: str) -> str:
    """비교용 정규화 — 공백·개정이력 주석만 제거하고 내용은 손대지 않는다."""
    s = re.sub(r"<개정[^>]*>|<신설[^>]*>|<전문개정[^>]*>", "", s)
    return re.sub(r"\s+", "", s)


def verify_corpus(corpus_path: str = None, oc: str = None, apply: bool = True):
    """공식 원문을 받아 코퍼스의 text를 교체하고 verification 상태를 갱신한다."""
    _load_dotenv()
    oc = oc or os.environ.get("LAW_API_OC")
    if not oc:
        print("✗ LAW_API_OC가 없습니다. .env에 LAW_API_OC=<이메일ID> 를 넣어주세요.")
        return 1

    path = corpus_path or DEFAULT_CORPUS
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    now = datetime.datetime.now().isoformat(timespec="seconds")
    changed = same = failed = 0

    for law in data["laws"]:
        name, kind = law.get("api_query", law["name"]), law.get("law_kind", "법률")
        print(f"\n■ {name}")
        try:
            mst = resolve_mst(oc, name, kind)
        except Exception as e:
            print(f"   ✗ 검색 실패: {type(e).__name__}: {e}")
            failed += len(law["articles"])
            continue
        if not mst:
            print("   ✗ 현행 법령을 찾지 못했습니다")
            failed += len(law["articles"])
            continue

        law["law_mst"] = mst
        try:
            official = fetch_articles(oc, mst)
        except Exception as e:
            print(f"   ✗ 본문 조회 실패: {type(e).__name__}: {e}")
            failed += len(law["articles"])
            continue
        print(f"   MST={mst} · 조문 {len(official)}개 수신")

        for art in law["articles"]:
            num, pno = art.get("article_num"), art.get("paragraph_num")
            branch = art.get("branch_num")  # 제2조의2 같은 가지조문 (없으면 None)
            src = official.get((num, branch))
            if not src:
                print(f"   ✗ {art['article_no']} — 원문에 없음")
                failed += 1
                continue

            if pno:  # 특정 항만 발췌 (예: 제9조제2항)
                key = {1: "①", 2: "②", 3: "③", 4: "④", 5: "⑤"}.get(pno)
                body = src["paragraphs"].get(key)
                if not body:
                    print(f"   ✗ {art['article_no']} — 제{pno}항을 찾지 못함")
                    failed += 1
                    continue
                official_text = re.sub(r"\s+", " ", body).strip()
            else:
                official_text = src["text"]

            identical = _norm(official_text) == _norm(art.get("text", ""))
            if identical:
                same += 1
                mark = "= 일치"
            else:
                changed += 1
                mark = "≠ 교체됨"

            if apply:
                art["text"] = official_text
                if src["title"] and not pno:
                    art["title"] = src["title"]
                art["verification"] = {
                    "status": "verified",
                    "verified_at": now,
                    "verified_by": f"law.go.kr OPEN API (MST={mst})",
                }
            print(f"   {mark}  {art['article_no']}({art['title']})  {len(official_text)}자")

    if apply:
        data["meta"]["verification_policy"]["current_state"] = (
            f"{now} 국가법령정보센터 원문 대조 완료 — 교체 {changed} / 기존일치 {same} / 실패 {failed}"
        )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n결과: 교체 {changed} · 기존일치 {same} · 실패 {failed}")
    if failed:
        print("※ 실패한 조문은 unverified로 남습니다 — 서비스 노출 전 확인 필요")
    return 0


# --------------------------------------------------------------------------
# 8. LLM 문장 다듬기 (선택) — OpenRouter
# --------------------------------------------------------------------------
# 이 계층은 "장식"이지 "경로"가 아니다. 판단·조문·금액·절차는 전부 이 함수 호출
# *이전에* 로컬에서 이미 확정되어 있다. LLM에게 시키는 일은 그 확정된 문장들을
# 하나의 자연스러운 안내문으로 다듬는 것뿐이고, 새 사실을 만들 여지를 주지 않기
# 위해 프롬프트에서 "제공된 문장 안의 정보만 쓰라"고 명시적으로 제한한다.
#
# 호출 실패·타임아웃·키 없음 → 예외 없이 None을 반환한다. 호출부는 None이면
# 로컬 문장을 그대로 쓴다("즉시 표시 후 교체" 패턴의 뒷단).
#
# SDK(openai/httpx)를 추가하지 않고 stdlib만 쓴다 — 배포 이미지에 의존성을
# 늘리지 않기 위해서다(OpenRouter는 OpenAI 호환 REST라 표준라이브러리로 충분하다).

_SYSTEM_PROMPT = (
    "당신은 금융사기 피해 상담 안내문을 다듬는 보조자입니다. "
    "아래 '확정된 정보'에 있는 사실·조문·금액·절차만 사용하여 한국어로 자연스럽고 "
    "차분한 안내 문장을 작성하세요. 절대로 확정된 정보에 없는 사실을 추가하거나, "
    "확률·보장·결과를 단정하지 마세요(예: '100% 환급됩니다' 금지). "
    "당황한 피해자가 읽는다는 것을 염두에 두고 짧고 명확하게 쓰세요. "
    "출력은 안내 문장만 반환하고 다른 설명을 덧붙이지 마세요."
)


def openrouter_config():
    _load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    return {
        "key": key,
        "model": os.environ.get("OPENROUTER_MODEL", "google/gemini-2.5-flash-lite"),
        "base_url": os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        "timeout": float(os.environ.get("LLM_TIMEOUT_S", "6")),
        "enabled": bool(key),
    }


def polish_with_llm(confirmed_info: str, cfg: dict = None, system_prompt: str = None) -> dict:
    """confirmed_info(이미 확정된 로컬 문장들)를 LLM으로 한 번 다듬는다.

    system_prompt를 생략하면 "문장 다듬기"용 기본 프롬프트(_SYSTEM_PROMPT)를 쓴다.
    ChatSession의 열린 질문 답변처럼 다른 화법이 필요하면 _CHAT_SYSTEM_PROMPT 등을
    넘긴다 — 두 경우 모두 "확정된 정보 밖으로 나가지 말라"는 제약은 동일하다.

    반환: {"text": str, "model": str, "elapsed_ms": float} 또는 실패 시 None.
    이 함수가 None을 반환해도 서비스는 로컬 문장으로 완전히 동작해야 한다 — 그것이
    이 모듈의 설계 전제(§ .env.example 주석)다.
    """
    import urllib.error
    import urllib.request

    cfg = cfg or openrouter_config()
    if not cfg["enabled"]:
        return None

    body = json.dumps({
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt or _SYSTEM_PROMPT},
            {"role": "user", "content": f"확정된 정보:\n{confirmed_info}"},
        ],
        "temperature": 0.3,
        "max_tokens": 600,
    }).encode("utf-8")

    req = urllib.request.Request(
        cfg["base_url"].rstrip("/") + "/chat/completions",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {cfg['key']}",
            "Content-Type": "application/json",
            # OpenRouter 권장 헤더 — 없어도 동작하지만 대시보드 식별에 쓰인다.
            "HTTP-Referer": "https://kb-safeguard.local",
            "X-Title": "KB Safeguard Complaint Advisor",
        },
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=cfg["timeout"]) as r:
            data = json.loads(r.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        if not text:
            return None
        return {"text": text, "model": cfg["model"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError,
            json.JSONDecodeError, ValueError) as e:
        # 실패 사유는 CLI 디버깅용으로만 stderr에 남기고, 호출부에는 None만 전달한다.
        print(f"   [llm] 폴백(로컬 문장 사용) — {type(e).__name__}: {e}", file=sys.stderr)
        return None


# --------------------------------------------------------------------------
# 9. CLI
# --------------------------------------------------------------------------

SAMPLES = [
    "주차장에 붙은 QR코드 찍었더니 앱이 깔리고 방금 320만원이 빠져나갔어요",
    "검찰이라면서 제 계좌가 범죄에 연루됐다고 안전계좌로 옮기라고 해서 송금했습니다",
    "원금보장 된다고 해서 펀드 가입했는데 손실이 났고 설명은 제대로 못 들었어요",
    "제가 만들지도 않은 계좌가 제 명의로 개설돼 있었습니다",
]


def _print_advice(advisor, text, use_llm=False):
    r = advisor.advise(text)
    ui = r["ui"]
    print(f"\n{'─' * 78}")
    print(f"■ 민원: {text}")
    ct = r["case_type"]
    print(f"  유형: {ct['label'] if ct else '미분류'}"
          + (f" (확신 {ct['confidence']})" if ct else ""))
    print(f"  {ui['icon']} [{r['urgency']}] {ui['headline']}  ·  {r['elapsed_ms']}ms")
    print(f"  골든타임: {r['golden_time']['message']}")
    facts = r["facts"]
    print(f"  사실추출: 송금={facts['transferred']}  금액={facts['amount']}  수단={facts['channel']}")

    print("  액션플랜:")
    for a in r["actions"]:
        basis = f"  [근거: {a['basis']['law']} {a['basis']['article_no']}]" if a.get("basis") else ""
        print(f"   {a['order']}. {a['title']} — {a['how']}{basis}")

    print(f"  필요서류: {', '.join(r['documents']) or '-'}")
    print("  신청서 초안:")
    for line in r["draft"].splitlines():
        print(f"    {line}")

    if use_llm:
        prompt = advisor.build_llm_prompt(r)
        polished = polish_with_llm(prompt)
        if polished:
            print(f"\n  [LLM 다듬기 · {polished['model']} · {polished['elapsed_ms']}ms]")
            print(f"    {polished['text']}")
        else:
            print("\n  [LLM 다듬기 생략 — 키 없음/실패, 로컬 문장 그대로 사용]")


def main():
    if "--verify" in sys.argv:
        sys.exit(verify_corpus())
    if "--build" in sys.argv:
        build_embeddings()
        return

    corpus = RegulationCorpus()

    print("=" * 78)
    print(f"코퍼스: {corpus.path}")
    print(f"  법령 {len(corpus.raw['laws'])}건 · 조문 {len(corpus.articles)}개 · "
          f"피해유형 {len(corpus.case_types)}종 · 액션 {len(corpus.actions)}개")

    v = corpus.validate()
    if v["problems"]:
        print(f"\n  ✗ 무결성 오류 {len(v['problems'])}건:")
        for p in v["problems"]:
            print(f"     - {p}")
    else:
        print("  ✓ 참조 무결성 이상 없음 (조문↔유형↔액션↔서류)")

    if v["unverified"]:
        print(f"  ⚠ 미검증 조문 {len(v['unverified'])}/{len(corpus.articles)}개 "
              f"— 서비스 노출 전 국가법령정보센터 원문 대조 필요")
    else:
        print("  ✓ 전 조문 국가법령정보센터 원문 검증 완료")

    if corpus.embed.ready:
        print(f"  ✓ 임베딩 하이브리드 검색 활성 ({EMBED_MODEL_ID}, 조문 {len(corpus.embed.article_ids)}개 색인)")
    else:
        print("  ⚠ 임베딩 미빌드 — BM25 단독 검색으로 동작 중 (python3 complaint_advisor.py --build)")
    print("=" * 78)

    use_llm = "--llm" in sys.argv
    args = [a for a in sys.argv[1:] if a not in ("--llm", "--verify")]
    advisor = ComplaintAdvisor(corpus_path=corpus.path)

    texts = [" ".join(args)] if args else SAMPLES
    for t in texts:
        _print_advice(advisor, t, use_llm=use_llm)
    print()


if __name__ == "__main__":
    main()
