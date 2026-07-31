"""
safe_qr_lens.py — 안심 QR 렌즈 핵심 추론 엔진 (단일 진입점)

외부에는 사실상 SafeQRLens.check() 하나만 노출한다.
train.py / evaluate.py 는 이 파일의 normalize_url() / extract_features() /
CHAR_VOCAB / encode_chars() 를 그대로 import 해서 쓴다 — 학습·평가·서비스가
서로 다른 특징 추출 로직을 갖게 되는 사고(train/serve skew)를 원천 차단하기 위함이다.

배포 시 필요한 것은 이 파일 + app.py + templates/ + mock_data.json + artifacts/ 뿐이다.
artifacts/(student.onnx, gbdt.joblib, ngram_lm.npz, conformal.npz, meta.json)가 없어도
동작한다 — 해당 head를 빼고 남은 head들로 가중치를 재정규화하는 graceful degradation.
"""
from __future__ import annotations

import json
import math
import os
import re
import socket
import string
import time
from collections import Counter
from urllib.parse import parse_qsl, urlsplit

# --------------------------------------------------------------------------
# 0. 공유 상수 — train.py / evaluate.py 가 그대로 import 한다
# --------------------------------------------------------------------------

SPECIAL_CHARS = set('!@#$%^&*()_+=[]{};:,.<>?/')  # 참고 논문이 정의한 특수문자 집합
SUSPICIOUS_KEYWORDS = [
    'login', 'verify', 'secure', 'account', 'update', 'confirm',
    'pay', 'payment', 'banking', 'signin', 'wallet', 'unlock', 'suspend',
]
SHORTENER_DOMAINS = {
    'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'is.gd', 'buff.ly',
    'ow.ly', 'rebrand.ly', 'cutt.ly', 'shorturl.at', 'tiny.cc',
}
RISKY_TLDS = {
    'xyz', 'top', 'click', 'work', 'support', 'fit', 'gq', 'tk', 'ml',
    'cf', 'ga', 'loan', 'win', 'review', 'stream', 'men', 'date', 'racing',
    'party', 'accountant', 'download', 'zip', 'mov',
}

# 호모글리프(시각적으로 혼동되는 문자) 정규화 테이블 — Woodbridge et al. 2018 경량화
_HOMO_MULTI = [('rn', 'm'), ('vv', 'w'), ('cl', 'd')]
_HOMO_SINGLE = {
    '0': 'o', '1': 'l', '3': 'e', '4': 'a', '5': 's', '7': 't',
    '@': 'a', '$': 's',
    'і': 'i', 'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x',  # 키릴 동형자
}

# 논문 표1·표2 특징(9종) + 확장 특징 — 순서가 곧 특징벡터 순서이므로 절대 임의 변경 금지.
# 새 특징을 추가할 때는 반드시 이 리스트 끝에 append 한다 (학습된 artifacts와의 정합성 유지).
FEATURE_NAMES = [
    # --- (A) 참고 논문 재현 특징 ---
    "protocol_is_https",       # Protocol
    "hostname_len",            # Hostname
    "path_len",                # Path
    "params_len",              # Params
    "query_params_count",      # Query_Params
    "fragment_len",            # Fragment
    "special_char_count",      # 특수문자 개수
    "url_length",              # URL 길이
    "url_bytes",                # UTF-8 바이트 크기
    # --- (B) 확장 특징 ---
    "subdomain_depth",
    "digit_ratio",
    "digit_count",
    "is_ip_host",
    "has_port",
    "is_shortener",
    "suspicious_keyword_count",
    "risky_tld",
    "has_at_symbol",
    "double_slash_in_path",
    "is_punycode",
    "hostname_entropy",
    "path_entropy",
    "url_entropy",
    "hyphen_count",
    "hyphen_in_hostname",
    "dot_count",
    "underscore_count",
    "equal_count",
    "ampersand_count",
    "percent_encoded_count",
    "tld_len",
    "has_www",
    "path_depth",
    "has_query",
    "has_fragment",
    "vowel_consonant_ratio",
    "repeated_char_ratio",
    "dga_score",
]

CHAR_VOCAB_STR = string.ascii_lowercase + string.digits + ":/.-_?=&%#@~+,;'\"()[]{}!$^*| \t"
CHAR_VOCAB = {c: i + 1 for i, c in enumerate(CHAR_VOCAB_STR)}  # 0 = padding/unknown
MAX_URL_CHARS = 200  # Char-CNN / Student 입력 길이 고정값


# --------------------------------------------------------------------------
# 1. URL 정규화 — 학습과 추론이 반드시 공유해야 하는 함수
# --------------------------------------------------------------------------

def normalize_url(raw: str) -> str:
    """스킴이 없는 URL(Kaggle 계열: 'diaryofagameaddict.com')과
    있는 URL(URLhaus: 'http://1.2.3.4:59732/bin.sh')을 http(s):// 붙은 형태로 통일한다.
    이 함수가 학습과 추론에서 어긋나면 실사용 정확도가 붕괴하므로 절대 이 파일 밖에서
    별도로 재구현하지 않는다."""
    if raw is None:
        return ""
    url = raw.strip()
    if not url:
        return url
    if "://" not in url:
        url = "http://" + url
    return url


def split_url(raw: str):
    url = normalize_url(raw)
    try:
        parts = urlsplit(url)
    except Exception:
        parts = urlsplit("http://" + re.sub(r"^\w+://", "", raw or ""))
    hostname = (parts.hostname or "").lower()
    return parts, hostname


def safe_port(parts) -> int | None:
    """urlsplit()의 .port는 지연평가라 netloc의 포트 자리가 숫자가 아니면(예: 손상된 실데이터
    'host:6013외') 파싱 시점이 아니라 여기서 ValueError를 던진다. 판정 엔진은 어떤 입력에도
    죽으면 안 되므로 실패 시 포트 없음으로 취급한다."""
    try:
        return parts.port
    except ValueError:
        return None


def encode_chars(raw_url: str, max_len: int = MAX_URL_CHARS):
    """Char-CNN(Student) 입력용 정수 시퀀스. train.py(torch)와 safe_qr_lens.py(onnxruntime)가 공유."""
    url = normalize_url(raw_url).lower()[:max_len]
    ids = [CHAR_VOCAB.get(c, 0) for c in url]
    ids += [0] * (max_len - len(ids))
    return ids


# --------------------------------------------------------------------------
# 2. 특징 추출 — 논문 9종 + 확장 30여종
# --------------------------------------------------------------------------

def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _dga_score_fallback(hostname: str) -> float:
    """ngram_lm.npz(학습된 문자 bigram 언어모델)이 없을 때 쓰는 근사치.
    모음 비율이 낮고 엔트로피가 높을수록 DGA(알고리즘 생성 도메인)에 가깝다고 본다."""
    label = hostname.split(".")[0] if hostname else ""
    if not label:
        return 0.0
    vowels = sum(1 for c in label if c in "aeiou")
    vowel_ratio = vowels / len(label)
    ent = _shannon_entropy(label)
    # 정상 단어는 모음비율↑ 엔트로피↓, DGA 도메인은 반대 경향
    score = (1 - vowel_ratio) * 0.5 + min(ent / 4.0, 1.0) * 0.5
    return round(min(max(score, 0.0), 1.0), 4)


_dga_scorer = {"fn": _dga_score_fallback}  # train.py가 ngram 기반 함수로 교체 가능한 훅


def make_dga_scorer(chars, logprob):
    """문자 bigram 로그우도 행렬(chars, logprob)로부터 DGA 스코어러를 만든다.
    train.py(학습 시 npz 저장 직전 self-check용)와 safe_qr_lens._ModelBundle(서빙 시 로딩용)가
    이 함수 하나를 공유해 스코어링 로직이 갈라지지 않게 한다."""
    import numpy as np

    chars = list(chars)
    idx = {c: i for i, c in enumerate(chars)}
    unk = len(chars) - 1
    baseline = float(np.mean(logprob)) if hasattr(logprob, "__len__") else 0.0

    def _fn(hostname: str) -> float:
        label = hostname.split(".")[0] if hostname else ""
        if len(label) < 2:
            return 0.0
        lps = []
        for i in range(1, len(label)):
            a = idx.get(label[i - 1], unk)
            b = idx.get(label[i], unk)
            lps.append(logprob[a, b])
        avg_lp = sum(lps) / len(lps)
        return _sigmoid((baseline - avg_lp) * 1.5)

    return _fn


def extract_features(raw_url: str) -> dict:
    """FEATURE_NAMES와 1:1 대응하는 dict를 반환한다."""
    parts, hostname = split_url(raw_url)
    url = normalize_url(raw_url)
    scheme = parts.scheme or ""
    path = parts.path or ""
    query = parts.query or ""
    fragment = parts.fragment or ""
    # Params: RFC 상 path 세그먼트의 ';' 이후 부분. 대다수 URL엔 없지만 논문 표1 재현을 위해 추출.
    params = path.split(";", 1)[1] if ";" in path else ""

    tld = hostname.rsplit(".", 1)[-1] if "." in hostname else ""
    letters = [c for c in hostname if c.isalpha()]
    vowels = sum(1 for c in letters if c in "aeiou")
    max_run = 1
    if url:
        run = 1
        for i in range(1, len(url)):
            run = run + 1 if url[i] == url[i - 1] else 1
            max_run = max(max_run, run)

    feats = {
        "protocol_is_https": 1 if scheme == "https" else 0,
        "hostname_len": len(hostname),
        "path_len": len(path),
        "params_len": len(params),
        "query_params_count": len(parse_qsl(query)),
        "fragment_len": len(fragment),
        "special_char_count": sum(1 for c in url if c in SPECIAL_CHARS),
        "url_length": len(url),
        "url_bytes": len(url.encode("utf-8")),
        "subdomain_depth": max(hostname.count(".") - 1, 0) if hostname else 0,
        "digit_ratio": (sum(c.isdigit() for c in url) / len(url)) if url else 0.0,
        "digit_count": sum(c.isdigit() for c in url),
        "is_ip_host": 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", hostname) else 0,
        "has_port": 1 if safe_port(parts) else 0,
        "is_shortener": 1 if hostname in SHORTENER_DOMAINS else 0,
        "suspicious_keyword_count": sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url.lower()),
        "risky_tld": 1 if tld in RISKY_TLDS else 0,
        "has_at_symbol": 1 if "@" in url else 0,
        "double_slash_in_path": 1 if "//" in path else 0,
        "is_punycode": 1 if "xn--" in hostname else 0,
        "hostname_entropy": round(_shannon_entropy(hostname), 4),
        "path_entropy": round(_shannon_entropy(path), 4),
        "url_entropy": round(_shannon_entropy(url), 4),
        "hyphen_count": url.count("-"),
        "hyphen_in_hostname": hostname.count("-"),
        "dot_count": url.count("."),
        "underscore_count": url.count("_"),
        "equal_count": url.count("="),
        "ampersand_count": url.count("&"),
        "percent_encoded_count": url.count("%"),
        "tld_len": len(tld),
        "has_www": 1 if hostname.startswith("www.") else 0,
        "path_depth": len([p for p in path.split("/") if p]),
        "has_query": 1 if query else 0,
        "has_fragment": 1 if fragment else 0,
        "vowel_consonant_ratio": (vowels / len(letters)) if letters else 0.0,
        "repeated_char_ratio": (max_run / len(url)) if url else 0.0,
        "dga_score": _dga_scorer["fn"](hostname),
    }
    return feats


def feature_vector(raw_url: str):
    feats = extract_features(raw_url)
    vec = [float(feats[name]) for name in FEATURE_NAMES]
    return vec, feats


# --------------------------------------------------------------------------
# 3. Tier 0 — 결정론적 지식 계층 (화이트리스트 / 호모글리프 / 콤보스쿼팅 / 위치)
# --------------------------------------------------------------------------

def homoglyph_normalize(s: str) -> str:
    s = s.lower()
    for multi, rep in _HOMO_MULTI:
        s = s.replace(multi, rep)
    return "".join(_HOMO_SINGLE.get(c, c) for c in s)


def levenshtein(a: str, b: str) -> int:
    """외부 패키지 없이 동작하는 순수 파이썬 편집거리."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def brand_similarity(hostname: str, official_domains: list):
    """공식 금융/브랜드 도메인과 호모글리프/타이포/콤보스쿼팅 관계인지 탐지한다.
    - homoglyph : 시각 정규화 후 공식 도메인과 완전 일치 (예: w00ribank.com)
    - typosquat : 정규화 후에도 Levenshtein 거리 1~2 (예: wooribnak.com)
    - combosquat: 공식 브랜드 라벨을 포함하지만 공식 도메인/그 하위도메인이 아님 (예: kbstar-pay.com)
    Kintis et al. CCS'17의 combosquatting 정의를 라벨 단위 편집거리로 근사한다.

    브랜드 라벨이 3자 이하(예: 공공기관 축약 도메인 cs.go.kr → "cs")면 무관한 정상 호스트네임에
    부분문자열로 우연히 등장할 확률이 높아 대량 오탐을 낸다 — 실제로 official_domains를 586개로
    늘렸을 때 외부 벤치마크 정확도가 10%p 가까이 떨어지는 것으로 확인됐다. 그래서 라벨 기반 매칭은
    4자 이상에서만 수행한다."""
    if not hostname or "." not in hostname:
        return None
    h_norm = homoglyph_normalize(hostname)
    labels = [l for l in re.split(r"[.\-]", hostname) if l]

    best = None

    def better(cand):
        nonlocal best
        rank = {"homoglyph": 0, "typosquat": 1, "combosquat": 2}
        if best is None or rank[cand["kind"]] < rank[best["kind"]]:
            best = cand
        elif rank[cand["kind"]] == rank[best["kind"]] and cand["distance"] < best["distance"]:
            best = cand

    for od in official_domains:
        dom = od["domain"]
        brand_label = dom.split(".")[0]

        if hostname == dom or hostname.endswith("." + dom):
            return None  # 공식 도메인 자체이거나 정당한 하위 도메인 — 위조 아님

        if h_norm == dom:
            better({"official": dom, "brand": od["brand"], "kind": "homoglyph", "distance": 0})
            continue

        dist = levenshtein(h_norm, dom)
        if 0 < dist <= 2:
            better({"official": dom, "brand": od["brand"], "kind": "typosquat", "distance": dist})

        if len(brand_label) >= 4 and brand_label in hostname and not hostname.endswith("." + dom):
            better({"official": dom, "brand": od["brand"], "kind": "combosquat", "distance": dist})
            continue

        if len(brand_label) >= 4:
            for lbl in labels:
                if not lbl or abs(len(lbl) - len(brand_label)) > 2:
                    continue
                ld = levenshtein(lbl, brand_label)
                if 0 < ld <= 1:
                    better({"official": dom, "brand": od["brand"], "kind": "combosquat", "distance": ld})

    return best


def haversine_m(lat1, lng1, lat2, lng2) -> float:
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def nearby_reports(lat, lng, reports, radius_m: float = 50.0):
    if lat is None or lng is None:
        return []
    out = []
    for r in reports:
        d = haversine_m(lat, lng, r["lat"], r["lng"])
        if d <= radius_m:
            out.append({**r, "distance_m": round(d, 1)})
    return sorted(out, key=lambda x: x["distance_m"])


def tier0_check(hostname: str, norm_url: str, data: dict):
    """화이트리스트/위조 브랜드를 즉시 판정한다. None이면 Tier1로 넘어간다."""
    merchants = data.get("merchants", [])
    officials = data.get("official_domains", [])

    match = brand_similarity(hostname, officials)
    if match is not None:
        suggested_url = f"https://{match['official']}"
        kind_ko = {"homoglyph": "시각적 위조(호모글리프)", "typosquat": "오타 위조",
                   "combosquat": "브랜드명 도용(콤보스쿼팅)"}[match["kind"]]
        return {
            "verdict": "BLOCK",
            "reason": f"공식 도메인 '{match['official']}'({match['brand']})의 {kind_ko}로 의심됩니다.",
            "merchant": None,
            "typosquat": {
                "official": match["official"],
                "brand": match["brand"],
                "kind": match["kind"],
                "suggested_url": suggested_url,
            },
        }

    merchant = next((m for m in merchants if m["domain"] == hostname), None)
    if merchant is not None:
        return {
            "verdict": "SAFE",
            "reason": f"은행 가맹점 DB에 등록된 정상 결제처입니다: {merchant['name']}",
            "merchant": merchant,
            "typosquat": None,
        }

    return None


# --------------------------------------------------------------------------
# 4. Tier 1 — 경량 앙상블 (Student ONNX + GBDT), graceful degradation 지원
# --------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


def heuristic_fallback_score(feats: dict) -> float:
    """artifacts/ 가 전혀 없을 때(학습 전) 특징 추출 파이프라인만으로도 동작을 보여주기 위한
    설명 가능한 규칙기반 폴백. 실제 판별력은 학습된 모델(Tier1)이 담당한다."""
    score = 0.0
    score += 0.30 if feats["is_ip_host"] else 0.0
    score += 0.15 if feats["risky_tld"] else 0.0
    score += 0.10 if feats["is_shortener"] else 0.0
    score += 0.08 if not feats["protocol_is_https"] else 0.0
    score += 0.05 if feats["has_at_symbol"] else 0.0
    score += min(feats["suspicious_keyword_count"] * 0.06, 0.18)
    score += min(feats["special_char_count"] / max(feats["url_length"], 1) * 0.5, 0.15)
    score += min(feats["hostname_entropy"] / 6.0, 1.0) * 0.10
    score += feats["dga_score"] * 0.15
    return round(min(max(score, 0.0), 1.0), 4)


class _ModelBundle:
    """artifacts/ 로부터 로드된(혹은 누락된) 모델들을 보관한다."""

    def __init__(self, artifacts_dir: str):
        self.artifacts_dir = artifacts_dir
        self.onnx_session = None
        self.gbdt_bundle = None  # {'model':..., 'meta_learner':..., 'calibrator':..., 'feature_names':...}
        self.meta = {}
        self.conformal = None
        self._load()

    def _p(self, name):
        return os.path.join(self.artifacts_dir, name)

    def _load(self):
        meta_path = self._p("meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as f:
                    self.meta = json.load(f)
            except Exception:
                self.meta = {}

        onnx_path = self._p("student.onnx")
        if os.path.exists(onnx_path):
            try:
                import onnxruntime as ort
                # URL 1건 추론은 극도로 가벼워 스레드가 많을수록 오히려 손해다.
                # 컨테이너 cgroup 환경에서 코어 수만큼 스레드를 띄우면 affinity 경고가 대량 발생하므로 고정한다.
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                self.onnx_session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            except Exception:
                self.onnx_session = None

        gbdt_path = self._p("gbdt.joblib")
        if os.path.exists(gbdt_path):
            try:
                import joblib
                self.gbdt_bundle = joblib.load(gbdt_path)
            except Exception:
                self.gbdt_bundle = None

        # DGA n-gram 언어모델은 숫자 배열(npz)로만 저장한다 — 클로저/함수를 joblib으로 피클링하면
        # 프로세스·버전이 달라질 때 깨지기 쉽다. 로딩 시점에 이 프로세스 안에서 스코어러를 새로 구성한다.
        ngram_path = self._p("ngram_lm.npz")
        if os.path.exists(ngram_path):
            try:
                import numpy as np
                data = np.load(ngram_path, allow_pickle=True)
                _dga_scorer["fn"] = make_dga_scorer(list(data["chars"]), data["logprob"])
            except Exception:
                pass

        conformal_path = self._p("conformal.npz")
        if os.path.exists(conformal_path):
            try:
                import numpy as np
                data = np.load(conformal_path)
                self.conformal = {k: data[k] for k in data.files}
            except Exception:
                self.conformal = None

    @property
    def ready(self) -> bool:
        return self.onnx_session is not None or self.gbdt_bundle is not None


def _infer_student(bundle: _ModelBundle, norm_url: str):
    if bundle.onnx_session is None:
        return None
    try:
        import numpy as np
        ids = encode_chars(norm_url)
        x = np.array([ids], dtype=np.int64)
        input_name = bundle.onnx_session.get_inputs()[0].name
        out = bundle.onnx_session.run(None, {input_name: x})[0]
        prob = float(np.asarray(out).reshape(-1)[-1])
        return min(max(prob, 0.0), 1.0)
    except Exception:
        return None


def _infer_gbdt(bundle: _ModelBundle, vec):
    if bundle.gbdt_bundle is None:
        return None
    try:
        import numpy as np
        model = bundle.gbdt_bundle["model"]
        x = np.array([vec], dtype=np.float64)
        prob = float(model.predict_proba(x)[0][1])
        return min(max(prob, 0.0), 1.0)
    except Exception:
        return None


def combine_heads(bundle: _ModelBundle, head_scores: dict, feats: dict):
    """OOF 스태킹 메타러너가 있으면 그것으로, 없으면 가용 head의 단순 평균으로 결합한다.
    head 하나가 빠져도(파일 없음/로드 실패) 남은 head로 가중치를 재정규화한다."""
    if not head_scores:
        return heuristic_fallback_score(feats), "heuristic_fallback"

    bundle_ok = bundle.gbdt_bundle is not None and "meta_learner" in (bundle.gbdt_bundle or {})
    if bundle_ok and set(["student", "gbdt"]).issubset(head_scores.keys()):
        try:
            import numpy as np
            meta_learner = bundle.gbdt_bundle["meta_learner"]
            x = np.array([[head_scores["student"], head_scores["gbdt"]]])
            raw = float(meta_learner.predict_proba(x)[0][1])
            calibrator = bundle.gbdt_bundle.get("calibrator")
            if calibrator is not None:
                raw = float(calibrator.predict([raw])[0])
            return min(max(raw, 0.0), 1.0), "stacked_meta_learner"
        except Exception:
            pass

    avg = sum(head_scores.values()) / len(head_scores)
    return min(max(avg, 0.0), 1.0), "simple_average(" + ",".join(head_scores.keys()) + ")"


# --------------------------------------------------------------------------
# 5. Tier 2 — 심층 검증 (WARN/ABSTAIN일 때만, 비동기 성격의 짧은 타임아웃 조회)
# --------------------------------------------------------------------------

def tier2_lookup(hostname: str, timeout_s: float = 1.2):
    """실 서비스라면 WHOIS 등록일/등록기관, DNS, 리다이렉트 체인을 조회해 캐싱한다.
    본 프로토타입은 외부 유료/속도제한 WHOIS API 없이도 구조를 증명하기 위해
    표준 라이브러리 DNS 조회를 대리 신호로 사용한다: 짧은 시간 내 응답이 없거나
    해석되지 않는 도메인은 최근 생성된(burner) 도메인일 가능성이 높다."""
    t0 = time.perf_counter()
    resolvable = False
    try:
        socket.setdefaulttimeout(timeout_s)
        socket.gethostbyname(hostname)
        resolvable = True
    except Exception:
        resolvable = False
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "dns_resolvable": resolvable,
        "lookup_ms": elapsed_ms,
        "note": "실서비스에서는 WHOIS 등록일·등록기관·DNS·리다이렉트 체인을 여기서 조회하고 캐싱한다.",
    }


# --------------------------------------------------------------------------
# 6. UI 빌더 — 엔진이 직접 화면 문구를 만들어 중복 구현을 막는다
# --------------------------------------------------------------------------

def build_ui(verdict: str, ctx: dict) -> dict:
    if verdict == "SAFE":
        merchant = ctx.get("merchant")
        body = f"검증된 가맹점입니다: {merchant['name']}" if merchant else "안전한 링크로 확인되었습니다."
        return {"color": "green", "icon": "✅", "headline": "안전 확인", "body": body, "actions": []}

    if verdict == "BLOCK":
        actions = []
        ts = ctx.get("typosquat")
        if ts:
            actions.append({"type": "redirect", "label": f"올바른 {ts['brand']} 공식 페이지로 이동", "url": ts["suggested_url"]})
        actions.append({"type": "report", "label": "이 위치 신고하기"})
        # 모듈 간 인계 — 차단이 항상 제때 이뤄지는 건 아니다. 사용자가 "이미 송금했다"를
        # 누르면 별도 판단 없이 상담 어시스턴트(complaint_advisor)로 그대로 넘긴다.
        actions.append({"type": "handoff", "label": "이미 송금하셨나요? → 대처 방법 안내받기", "url": "/advisor"})
        reasons = "; ".join(ctx.get("reasons", [])) or "다수의 위험 신호가 감지되었습니다."
        return {
            "color": "red", "icon": "⚠️", "headline": "큐싱(가짜 QR) 의심! 접속을 차단했습니다",
            "body": reasons, "actions": actions,
        }

    if verdict == "ABSTAIN":
        return {
            "color": "yellow", "icon": "🔍", "headline": "정밀 검증 중입니다",
            "body": "이례적인 패턴이 발견되어 추가 확인을 진행합니다. 잠시만 기다려 주세요.",
            "actions": [{"type": "report", "label": "이 위치 신고하기"}],
        }

    # WARN
    reasons = "; ".join(ctx.get("reasons", [])) or "일부 위험 신호가 감지되었습니다."
    return {
        "color": "orange", "icon": "⚠️", "headline": "주의가 필요한 QR입니다",
        "body": reasons,
        "actions": [{"type": "report", "label": "이 위치 신고하기"}, {"type": "proceed_with_caution", "label": "위험을 감수하고 계속"}],
    }


# --------------------------------------------------------------------------
# 7. SafeQRLens — 단일 진입점
# --------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))


class SafeQRLens:
    def __init__(self, artifacts_dir: str | None = None, data_path: str | None = None):
        self.artifacts_dir = artifacts_dir or os.path.join(_HERE, "artifacts")
        self.data_path = data_path or os.path.join(_HERE, "mock_data.json")
        with open(self.data_path, encoding="utf-8") as f:
            self.data = json.load(f)
        self.bundle = _ModelBundle(self.artifacts_dir)

    def reload_data(self):
        with open(self.data_path, encoding="utf-8") as f:
            self.data = json.load(f)

    def add_report(self, url: str, lat: float, lng: float, place: str = ""):
        reports = self.data.setdefault("qshing_reports", [])
        new_id = (max((r["id"] for r in reports), default=0)) + 1
        entry = {
            "id": new_id, "place": place or "신고된 위치", "lat": lat, "lng": lng,
            "reported_url": normalize_url(url), "reported_at": None, "report_count": 1,
        }
        reports.append(entry)
        with open(self.data_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        return entry

    def check(self, url: str, lat: float | None = None, lng: float | None = None, deep: bool = False) -> dict:
        t0 = time.perf_counter()
        norm_url = normalize_url(url)
        _, hostname = split_url(norm_url)

        reports = self.data.get("qshing_reports", [])
        near = nearby_reports(lat, lng, reports)
        exact_hit = any(normalize_url(r.get("reported_url", "")) == norm_url and r.get("reported_url") for r in reports)

        result = {
            "url": norm_url, "hostname": hostname, "verdict": "SAFE", "risk_score": 0.0,
            "tier": 0, "conformal_p": None, "reasons": [], "features": None,
            "evidence": {"top_features": [], "head_scores": {}, "fusion": None},
            "merchant": None, "typosquat": None, "nearby_reports": near,
        }

        t0res = tier0_check(hostname, norm_url, self.data)
        if t0res is not None:
            result["verdict"] = t0res["verdict"]
            result["tier"] = 0
            result["merchant"] = t0res["merchant"]
            result["typosquat"] = t0res["typosquat"]
            result["reasons"] = [t0res["reason"]]
            result["risk_score"] = 0.02 if t0res["verdict"] == "SAFE" else 0.98
            if near:
                result["reasons"].append(f"반경 50m 내 큐싱 신고 {len(near)}건")
            result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            result["ui"] = build_ui(result["verdict"], result)
            return result

        vec, feats = feature_vector(norm_url)
        result["features"] = feats

        head_scores = {}
        s = _infer_student(self.bundle, norm_url)
        if s is not None:
            head_scores["student"] = s
        g = _infer_gbdt(self.bundle, vec)
        if g is not None:
            head_scores["gbdt"] = g

        risk_score, fusion = combine_heads(self.bundle, head_scores, feats)
        result["evidence"]["head_scores"] = head_scores
        result["evidence"]["fusion"] = fusion

        # 컨포멀 예측 기반 판단 보류(abstain) — Transcend(USENIX Sec'17/'22)의 간이 근사.
        # 보정용(calibration) 데이터에서의 신뢰도 분포 대비 이번 예측의 신뢰도가 유독 낮으면
        # (= 학습 분포 밖일 가능성) 즉시 단정하지 않고 Tier2 심층검증으로 넘긴다.
        conformal_p = None
        if self.bundle.conformal is not None and "cal_confidences" in self.bundle.conformal:
            cal = self.bundle.conformal["cal_confidences"]
            confidence = max(risk_score, 1 - risk_score)
            conformal_p = float((cal <= confidence).mean()) if len(cal) else None
        result["conformal_p"] = conformal_p

        if exact_hit:
            risk_score = max(risk_score, 0.97)
            result["reasons"].append("이 URL은 이 위치에서 큐싱으로 신고된 이력이 있습니다")
        elif near:
            risk_score = max(risk_score, 0.55)
            result["reasons"].append(f"반경 50m 내 큐싱 신고 {len(near)}건이 확인되었습니다")

        thr_block = self.bundle.meta.get("threshold_block", 0.80)
        thr_warn = self.bundle.meta.get("threshold_warn", 0.50)

        abstain_p = self.bundle.meta.get("abstain_p", 0.05)

        if risk_score >= thr_block:
            verdict = "BLOCK"
        elif conformal_p is not None and conformal_p < abstain_p and not exact_hit:
            verdict = "ABSTAIN"
            result["reasons"].append("학습 데이터 분포에서 벗어난 이례적인 패턴이라 정밀 검증이 필요합니다")
        elif risk_score >= thr_warn or near:
            verdict = "WARN"
        else:
            verdict = "SAFE"

        # 판정 근거: 위험 신호를 유발한 상위 특징을 사람이 읽을 수 있게 변환
        contrib = []
        if feats["is_ip_host"]:
            contrib.append(("is_ip_host", "도메인이 아닌 IP 주소로 직접 연결됩니다", 0.30))
        if feats["risky_tld"]:
            contrib.append(("risky_tld", "위험도가 높은 최상위도메인(TLD)을 사용합니다", 0.15))
        if not feats["protocol_is_https"]:
            contrib.append(("protocol_is_https", "암호화되지 않은 HTTP 프로토콜입니다", 0.08))
        if feats["suspicious_keyword_count"] > 0:
            contrib.append(("suspicious_keyword_count", "의심스러운 키워드가 URL에 포함되어 있습니다", 0.10))
        if feats["is_shortener"]:
            contrib.append(("is_shortener", "URL 단축 서비스를 사용해 목적지를 숨겼습니다", 0.10))
        if feats["dga_score"] > 0.6:
            contrib.append(("dga_score", "무작위로 생성된 듯한 도메인명입니다", 0.15))
        contrib.sort(key=lambda x: -x[2])
        result["evidence"]["top_features"] = [{"name": n, "reason": r, "contribution": c} for n, r, c in contrib[:5]]
        if not result["reasons"]:
            result["reasons"] = [c[1] for c in contrib[:3]] or ["뚜렷한 위험 신호가 발견되지 않았습니다"]

        if deep and verdict in ("WARN", "ABSTAIN"):
            t2 = tier2_lookup(hostname)
            result["tier2"] = t2
            if not t2["dns_resolvable"]:
                verdict = "BLOCK"
                risk_score = max(risk_score, 0.9)
                result["reasons"].append("DNS로 해석되지 않는 도메인입니다(최근 생성된 폐기용 도메인일 가능성)")
            elif verdict == "ABSTAIN":
                verdict = "WARN"  # DNS는 정상 해석됨 — 심층검증 결과 확정 판정 불가 시 WARN으로 완화
            result["tier"] = 2
        else:
            result["tier"] = 1

        result["verdict"] = verdict
        result["risk_score"] = round(risk_score, 4)
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        result["ui"] = build_ui(verdict, result)
        return result


# --------------------------------------------------------------------------
# 8. 상위 에이전트 통합용 function-calling 스키마
# --------------------------------------------------------------------------

TOOL_SPEC = {
    "name": "safe_qr_lens_check",
    "description": (
        "은행 앱 등 금융 접점에서 스캔된 QR 코드의 URL이 큐싱(가짜 QR)/피싱인지 실시간으로 "
        "판별한다. 화이트리스트 대조, 브랜드 위조(호모글리프·타이포·콤보스쿼팅) 탐지, "
        "AI 앙상블 위험도 판별, 위치 기반 신고이력 대조를 종합해 SAFE/WARN/BLOCK/ABSTAIN 중 "
        "하나로 판정하고 사용자에게 보여줄 UI 문구와 액션까지 함께 반환한다."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "QR 코드에서 스캔된 원문(URL 또는 도메인)"},
            "lat": {"type": "number", "description": "스캔 위치의 위도 (선택)"},
            "lng": {"type": "number", "description": "스캔 위치의 경도 (선택)"},
            "deep": {"type": "boolean", "description": "WARN 판정 시 Tier2 심층검증까지 수행할지 여부"},
        },
        "required": ["url"],
    },
}


def get_tool(artifacts_dir: str | None = None, data_path: str | None = None):
    """상위 에이전트가 `from safe_qr_lens import get_tool, TOOL_SPEC` 로 바로 도구를 등록할 수 있게 하는 헬퍼."""
    engine = SafeQRLens(artifacts_dir=artifacts_dir, data_path=data_path)

    def _tool(url: str, lat: float | None = None, lng: float | None = None, deep: bool = False):
        return engine.check(url, lat=lat, lng=lng, deep=deep)

    return _tool


# --------------------------------------------------------------------------
# 9. CLI 자체 검증 — python3 safe_qr_lens.py
# --------------------------------------------------------------------------

if __name__ == "__main__":
    lens = SafeQRLens()
    scenarios = [
        ("🛴 킥보드 QR (정상, 화이트리스트)", "https://kickgo-pay.kbstar.com/scan/A102", None, None),
        ("🅿️ 주차요금 QR (가짜, 신고이력 근처)", "http://parking-seoul-pay.xyz/fee", 37.5599, 126.9368),
        ("🏦 우리은행 호모글리프 위조", "http://w00ribank.com/login/verify", None, None),
        ("🍽️ 식당 테이블 QR (해외 미등록 서버)", "http://45.13.201.88/order?table=12", None, None),
    ]
    print(f"{'시나리오':38s}  판정      위험도   소요(ms)  Tier")
    print("-" * 80)
    for name, url, lat, lng in scenarios:
        r = lens.check(url, lat=lat, lng=lng, deep=True)
        print(f"{name:38s}  {r['verdict']:8s}  {r['risk_score']:.3f}   {r['elapsed_ms']:7.2f}  {r['tier']}")
        for reason in r["reasons"]:
            print(f"    - {reason}")
        if r.get("typosquat"):
            print(f"    → 안내: {r['typosquat']['suggested_url']}")
        print()
