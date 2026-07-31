"""
train.py — 안심 QR 렌즈 학습 파이프라인

수집(실시간 위협 피드 6종) → 전처리(길이·공간·시간 편향 제거) → 시간분할(TESSERACT) →
DGA n-gram 언어모델 → Teacher(URL-BPE Transformer) 파인튜닝 → Student(Char-CNN) 지식증류
→ ONNX export → LightGBM → OOF 스태킹 메타러너 → 확률보정 → 저FPR 운영 임계값 → 컨포멀 보정
→ artifacts/ 저장.

build_dataset() / time_group_split() / registrable_domain() 은 evaluate.py가 그대로 재사용한다
(baseline 재현·비교가 반드시 같은 데이터·같은 분할 위에서 이뤄져야 공정하기 때문).

사용법:
    python3 train.py           # FAST 모드(기본) — 수만 건 표본, 1~2 epoch, 수 분 내 완료. 파이프라인 검증용.
    python3 train.py --full    # 전체 규모 학습 — 공모전 제출용 최종 산출물.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import time
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

import safe_qr_lens as sql
from safe_qr_lens import (
    FEATURE_NAMES,
    MAX_URL_CHARS,
    CHAR_VOCAB,
    encode_chars,
    extract_features,
    make_dga_scorer,
    normalize_url,
    split_url,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
ARTIFACTS_DIR = os.path.join(HERE, "artifacts")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

SEED = 20260728
random.seed(SEED)
np.random.seed(SEED)

# --------------------------------------------------------------------------
# 0. eTLD+1(등록가능도메인) 근사 — TESSERACT 공간 편향(그룹 누수) 제거에 사용
# --------------------------------------------------------------------------

_MULTI_PART_SUFFIXES = {
    "co.kr", "or.kr", "ac.kr", "go.kr", "ne.kr", "pe.kr", "re.kr",
    "co.uk", "org.uk", "gov.uk", "ac.uk",
    "com.au", "net.au", "org.au",
    "co.jp", "or.jp", "ne.jp", "ac.jp", "go.jp",
    "com.br", "com.cn", "com.tw", "com.hk", "co.in", "com.mx", "com.sg",
    "github.io",
}


def registrable_domain(hostname: str) -> str:
    """정확한 Public Suffix List 없이도 실전에서 대부분 맞는 근사치.
    (엄밀함이 필요하면 tldextract로 교체 가능하지만, 오프라인 시연 안정성을 위해
    외부 의존성을 늘리지 않고 대표적인 다단 접미사만 하드코딩했다.)"""
    if not hostname:
        return hostname
    parts = hostname.split(".")
    if len(parts) <= 2:
        return hostname
    last2 = ".".join(parts[-2:])
    last3 = ".".join(parts[-3:])
    if last2 in _MULTI_PART_SUFFIXES:
        return last3 if len(parts) >= 3 else last2
    return last2


# --------------------------------------------------------------------------
# 1. 데이터 수집 — 실시간 위협 피드 6종 (모두 컨테이너에서 접근 검증 완료)
# --------------------------------------------------------------------------

def _cache_path(name: str) -> str:
    return os.path.join(DATA_DIR, name)


def _download(url: str, cache_name: str, timeout: int = 60) -> str | None:
    path = _cache_path(cache_name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
        return path
    except Exception as e:
        print(f"  [경고] {cache_name} 다운로드 실패({e}) — 캐시가 있으면 그것을 쓰고, 없으면 이 소스는 건너뜁니다")
        return path if os.path.exists(path) else None


def fetch_urlhaus() -> pd.DataFrame:
    path = _download("https://urlhaus.abuse.ch/downloads/csv_online/", "urlhaus.csv")
    if not path:
        return pd.DataFrame(columns=["url", "label", "ts", "source"])
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            try:
                # id,dateadded,url,url_status,last_online,threat,tags,urlhaus_link,reporter
                fields = next(pd.read_csv(io.StringIO(line), header=None).itertuples(index=False))
            except Exception:
                continue
            try:
                dateadded, url = fields[1], fields[2]
                rows.append({"url": url, "label": 1, "ts": pd.to_datetime(dateadded, errors="coerce"), "source": "urlhaus"})
            except Exception:
                continue
    return pd.DataFrame(rows)


def fetch_openphish() -> pd.DataFrame:
    path = _download("https://openphish.com/feed.txt", "openphish.txt")
    if not path:
        return pd.DataFrame(columns=["url", "label", "ts", "source"])
    with open(path, encoding="utf-8", errors="ignore") as f:
        urls = [l.strip() for l in f if l.strip()]
    now = pd.Timestamp.utcnow().tz_localize(None)
    return pd.DataFrame({"url": urls, "label": 1, "ts": now, "source": "openphish"})


def fetch_phishtank() -> pd.DataFrame:
    path = _download("https://data.phishtank.com/data/online-valid.csv", "phishtank.csv")
    if not path:
        return pd.DataFrame(columns=["url", "label", "ts", "source"])
    try:
        df = pd.read_csv(path, on_bad_lines="skip", engine="python")
    except Exception as e:
        print(f"  [경고] phishtank 파싱 실패: {e}")
        return pd.DataFrame(columns=["url", "label", "ts", "source"])
    url_col = "url" if "url" in df.columns else df.columns[1]
    ts_col = "submission_time" if "submission_time" in df.columns else None
    out = pd.DataFrame({
        "url": df[url_col],
        "label": 1,
        "ts": pd.to_datetime(df[ts_col], errors="coerce", utc=True).dt.tz_localize(None) if ts_col else pd.NaT,
        "source": "phishtank",
    })
    return out


def fetch_kisa() -> pd.DataFrame:
    """KISA(한국인터넷진흥원)가 공개한 2023년 피싱사이트 URL 27,582건 — 실제 신고일이 붙어있고
    han.gl/c11.kr 같은 한국형 단축URL이 다수 포함되어 있다. URLhaus/OpenPhish/PhishTank가
    전부 영어권 위주라 놓치는 국내 스미싱/큐싱 패턴을 보강한다. 원본은 로컬 정적 스냅샷이라
    다운로드가 아니라 저장소에 포함된 data/kisa_phishing_2023.csv를 그대로 읽는다."""
    path = _cache_path("kisa_phishing_2023.csv")
    if not os.path.exists(path):
        print("  [경고] kisa_phishing_2023.csv 없음 — 이 피드는 건너뜁니다")
        return pd.DataFrame(columns=["url", "label", "ts", "source"])
    df = pd.read_csv(path)
    df.columns = ["date", "url"]
    df = df.dropna(subset=["url"])
    return pd.DataFrame({
        "url": df["url"],
        "label": 1,
        "ts": pd.to_datetime(df["date"], errors="coerce"),
        "source": "kisa",
    })


def fetch_kaggle_faizann() -> pd.DataFrame:
    """참고 논문이 사용한 것과 같은 계열의 데이터셋(정상/악성 URL 42만건).
    baseline 재현·공정 비교를 위해 반드시 포함한다."""
    path = _download(
        "https://raw.githubusercontent.com/faizann24/Using-machine-learning-to-detect-malicious-URLs/master/data/data.csv",
        "kaggle_faizann.csv",
    )
    if not path:
        return pd.DataFrame(columns=["url", "label", "ts", "source"])
    df = pd.read_csv(path)
    df = df.dropna(subset=["url", "label"])
    label = (df["label"].astype(str).str.strip().str.lower() == "bad").astype(int)
    # 타임스탬프가 없는 정적 스냅샷 데이터 — 시간분할 테스트셋에서는 절대 쓰지 않고
    # 항상 학습 풀에만 포함시킨다 (아래 time_group_split 참고).
    return pd.DataFrame({"url": df["url"], "label": label, "ts": pd.NaT, "source": "kaggle_faizann"})


def fetch_tranco(n: int = 100_000) -> pd.DataFrame:
    path = _download("https://tranco-list.eu/top-1m.csv.zip", "tranco.zip")
    if not path:
        return pd.DataFrame(columns=["url", "label", "ts", "source"])
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        lines = z.read(name).decode().splitlines()
    domains = [l.split(",", 1)[1] for l in lines[:n] if "," in l]
    # 실제 등록/재확인 날짜를 알 수 없으므로, 악성 피드(URLhaus/PhishTank)가 커버하는 기간과
    # 같은 구간에 고르게 분산시킨다. 전부 같은 옛날 날짜로 고정하면(예: 2015-01-01) 정상 클래스가
    # 통째로 "과거(학습)" 쪽에만 쏠려 시간분할 테스트셋이 악성 단일 클래스가 되어버리는 실수가 있었다
    # (초기 구현에서 실제로 겪은 버그 — ROC AUC가 "정상 샘플 없음"으로 계산 불가했다).
    # 균등분산은 "언제 등록됐는지"가 아니라 "언제 정상임이 확인됐는지"의 근사치로 이해해야 한다.
    rng = np.random.RandomState(SEED + 7)
    start, end = pd.Timestamp("2018-01-01").value, pd.Timestamp.utcnow().tz_localize(None).value
    ts = pd.to_datetime(rng.randint(start, end, size=len(domains)))
    return pd.DataFrame({"url": domains, "label": 0, "ts": ts, "source": "tranco"})


def mitigate_scheme_bias(urls: pd.Series, seed: int = SEED) -> pd.Series:
    """Tranco·kaggle_faizann의 정상 URL은 원래 스킴도 없고 www 같은 서브도메인도 없는
    '순수 도메인만' 데이터다. normalize_url이 스킴 없는 URL을 전부 http://로 통일해버리면
    정상 클래스의 protocol_is_https·has_www·subdomain_depth가 사실상 항상 0이 되어버린다.
    악성 피드(URLhaus/PhishTank/OpenPhish/KISA)는 실제 캡처된 URL이라 스킴·www가 자연스럽게
    섞여있으므로, 모델이 "https거나 www가 붙으면 악성"이라는 얕은 규칙을 학습해버린다 —
    실제로 확인된 문제(https://google.com이 risk_score=1.0, www.google.com이 BLOCK으로 나옴,
    mitigate_length_bias와 같은 종류의 함정). 정상 쪽 스킴 없는 URL에도 현실적인 HTTPS 비율
    (전세계 웹트래픽 90%+가 HTTPS)과 www 비율을 합성 부여해 이 상관을 깨뜨린다."""
    rng = np.random.RandomState(seed)
    is_https = rng.random(len(urls)) < 0.9
    has_www = rng.random(len(urls)) < 0.5
    out = []
    for u, https, www in zip(urls, is_https, has_www):
        if "://" in u:
            out.append(u)
            continue
        host = ("www." + u) if www else u
        out.append(("https://" if https else "http://") + host)
    return pd.Series(out, index=urls.index)


def collect_raw(fast: bool) -> pd.DataFrame:
    print("[1/8] 실시간 위협 피드 6종 수집 중...")
    parts = []
    for name, fn in [
        ("urlhaus", fetch_urlhaus),
        ("openphish", fetch_openphish),
        ("phishtank", fetch_phishtank),
        ("kisa", fetch_kisa),
        ("kaggle_faizann", fetch_kaggle_faizann),
        ("tranco", lambda: fetch_tranco(20_000 if fast else 300_000)),
    ]:
        t0 = time.time()
        df = fn()
        print(f"  - {name}: {len(df):,}건 ({time.time()-t0:.1f}s)")
        parts.append(df)
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.dropna(subset=["url"])
    raw["url"] = raw["url"].astype(str)
    schemeless_benign = (raw.label == 0) & (~raw.url.str.contains("://"))
    raw.loc[schemeless_benign, "url"] = mitigate_scheme_bias(raw.loc[schemeless_benign, "url"], seed=SEED + 11)
    raw["url"] = raw["url"].map(normalize_url)
    raw = raw[raw["url"].str.len() > 4]
    raw = raw.drop_duplicates(subset=["url"])
    print(f"  합계(중복제거 후): {len(raw):,}건  악성={int((raw.label==1).sum()):,}  정상={int((raw.label==0).sum()):,}")
    return raw


# --------------------------------------------------------------------------
# 2. 전처리 — 길이 편향 제거 (가장 중요한 함정)
# --------------------------------------------------------------------------

_BENIGN_PATHS = [
    "/", "/about", "/products", "/products?id=1234&ref=home",
    "/blog/2024/07/how-it-works", "/search?q=hello+world", "/login",
    "/account/settings", "/ko/pricing", "/support/contact-us",
    "/images/logo.png", "/api/v1/users/42/profile",
]


def mitigate_length_bias(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Tranco/일부 Kaggle 벤치마크는 도메인만 있고, URLhaus/PhishTank는 긴 전체 URL이다.
    이대로 학습하면 모델이 "길면 악성"이라는 얕은 규칙을 배워 오프라인 지표만 부풀어 오른다.
    → 정상 도메인 일부에 그럴듯한 경로를 붙여 '긴 정상 URL'을 만들고,
      악성 URL 일부는 도메인만 잘라내 '짧은 악성 URL'을 만들어 길이-라벨 상관을 깨뜨린다."""
    rng = random.Random(seed)
    extra_rows = []

    benign_domain_only = df[(df.label == 0) & (~df.url.str.contains("/[^/]"))]
    sample_n = min(len(benign_domain_only), max(len(df) // 6, 2000))
    for _, row in benign_domain_only.sample(n=sample_n, random_state=seed).iterrows():
        path = rng.choice(_BENIGN_PATHS)
        extra_rows.append({"url": normalize_url(row.url) + path, "label": 0, "ts": row.ts, "source": row.source + "+synth_path"})

    malicious_full = df[(df.label == 1) & (df.url.str.len() > 40)]
    sample_n = min(len(malicious_full), max(len(df) // 8, 1500))
    for _, row in malicious_full.sample(n=sample_n, random_state=seed).iterrows():
        _, host = split_url(row.url)
        if host:
            extra_rows.append({"url": "http://" + host, "label": 1, "ts": row.ts, "source": row.source + "+domain_only"})

    extra = pd.DataFrame(extra_rows)
    out = pd.concat([df, extra], ignore_index=True).drop_duplicates(subset=["url"])
    print(f"  길이편향 완화: 정상 긴 경로 합성 {len(benign_domain_only[:sample_n]) if False else sample_n}건 규모 추가 "
          f"(총 {len(out):,}건)")
    return out


def balanced_sample(df: pd.DataFrame, n_benign: int, n_malicious: int, seed: int = SEED) -> pd.DataFrame:
    mal = df[df.label == 1]
    ben = df[df.label == 0]
    mal_n = min(len(mal), n_malicious)
    ben_n = min(len(ben), n_benign)
    out = pd.concat([
        mal.sample(n=mal_n, random_state=seed),
        ben.sample(n=ben_n, random_state=seed),
    ], ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_dataset(fast: bool):
    raw = collect_raw(fast)
    print("[2/8] 길이 편향 완화 중...")
    balanced_len = mitigate_length_bias(raw)
    n_ben, n_mal = (12_000, 8_000) if fast else (200_000, 100_000)
    df = balanced_sample(balanced_len, n_ben, n_mal)
    df["reg_domain"] = df["url"].map(lambda u: split_url(u)[1]).map(registrable_domain)
    print(f"  최종 데이터셋: {len(df):,}건 (악성 {int((df.label==1).sum()):,} / 정상 {int((df.label==0).sum()):,})")
    return df


# --------------------------------------------------------------------------
# 3. 시간·공간 분할 (TESSERACT: Pendlebury et al., USENIX Sec 2019)
# --------------------------------------------------------------------------

def time_group_split(df: pd.DataFrame, test_frac: float = 0.2):
    """무작위 분할은 '미래를 보고 과거를 맞히는' 부정행위다(TESSERACT).
    실제 타임스탬프가 있는 행(URLhaus/PhishTank/OpenPhish)만으로 시간순 컷을 정하고,
    타임스탬프가 없는 정적 스냅샷(kaggle_faizann/tranco)은 항상 학습 쪽에만 둔다.
    이후 eTLD+1(등록가능도메인)이 양쪽에 걸치면 전부 학습 쪽으로 몰아 그룹 누수를 막는다."""
    dated = df[df.ts.notna()].sort_values("ts")
    undated = df[df.ts.isna()]

    if len(dated) < 50:
        # 실시간 피드 다운로드가 실패해 날짜 있는 데이터가 부족한 경우의 안전장치:
        # 시간분할 대신 무작위 분할로 폴백하고 report에 이 사실을 명시한다.
        idx = np.random.RandomState(SEED).permutation(len(df))
        cut = int(len(df) * (1 - test_frac))
        train = df.iloc[idx[:cut]]
        test = df.iloc[idx[cut:]]
        return train.reset_index(drop=True), test.reset_index(drop=True), False

    # 클래스별로 따로 시간순 컷을 낸다. 위협 피드(악성)는 "현재 활성 상태인 최신 항목" 위주라
    # 최근 날짜에 쏠리는 반면, 정상 도메인은 실제 등록일을 몰라 균등분산으로 근사했다 —
    # 두 밀도가 다른데 전체를 한 번에 자르면 test 구간이 한쪽 클래스로 쏠려버린다
    # (초기 구현에서 실제로 test셋이 악성 385 : 정상 8로 붕괴하는 것을 확인했다).
    # 클래스별로 각자의 "가장 최근 test_frac"을 떼어내 합치면 이 쏠림을 피할 수 있다.
    train_parts, test_parts = [], []
    for label_value in dated.label.unique():
        sub = dated[dated.label == label_value]
        c = int(len(sub) * (1 - test_frac))
        train_parts.append(sub.iloc[:c])
        test_parts.append(sub.iloc[c:])
    train = pd.concat([undated] + train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)

    leaked_domains = set(train.reg_domain) & set(test.reg_domain)
    if leaked_domains:
        move = test[test.reg_domain.isin(leaked_domains)]
        test = test[~test.reg_domain.isin(leaked_domains)]
        train = pd.concat([train, move], ignore_index=True)

    return train.reset_index(drop=True), test.reset_index(drop=True), True


def random_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = SEED):
    """참고 논문 baseline 재현용 — 무작위 분할(공간·시간 편향 방치)."""
    idx = np.random.RandomState(seed).permutation(len(df))
    cut = int(len(df) * (1 - test_frac))
    return df.iloc[idx[:cut]].reset_index(drop=True), df.iloc[idx[cut:]].reset_index(drop=True)


# --------------------------------------------------------------------------
# 4. DGA 문자 bigram 언어모델 (참고 논문 식3 엔트로피를 확장한 실사용 신호)
# --------------------------------------------------------------------------

def train_dga_lm(benign_domains: list) -> tuple:
    chars = list("abcdefghijklmnopqrstuvwxyz0123456789-") + ["<unk>"]
    idx = {c: i for i, c in enumerate(chars)}
    counts = np.ones((len(chars), len(chars)))  # 라플라스 스무딩
    for dom in benign_domains:
        label = dom.split(".")[0].lower()
        for i in range(1, len(label)):
            a = idx.get(label[i - 1], idx["<unk>"])
            b = idx.get(label[i], idx["<unk>"])
            counts[a, b] += 1
    logprob = np.log(counts / counts.sum(axis=1, keepdims=True))
    return chars, logprob


# --------------------------------------------------------------------------
# entry point는 각 하위 단계가 완성된 뒤 이어서 작성한다 (train.py 2부에서 계속)
# --------------------------------------------------------------------------

def featurize(urls):
    return np.array([sql.feature_vector(u)[0] for u in urls], dtype=np.float64)


def group_safe_split(df: pd.DataFrame, frac_a: float, seed: int):
    """reg_domain이 양쪽에 걸치지 않도록 도메인 단위로 분할한다."""
    groups = df.reg_domain.unique()
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)
    cut = int(len(groups) * frac_a)
    a_groups = set(groups[:cut])
    a = df[df.reg_domain.isin(a_groups)].reset_index(drop=True)
    b = df[~df.reg_domain.isin(a_groups)].reset_index(drop=True)
    return a, b


# --------------------------------------------------------------------------
# 6. Teacher — URL 전용 BPE 토크나이저 + Transformer (URLTran 스타일), 처음부터 학습
# --------------------------------------------------------------------------

def train_teacher(train_urls, train_labels, fast: bool):
    """URLTran(Maneriker et al., RAID 2021)의 핵심 아이디어 — 자연어 사전학습 가중치가 아니라
    URL 코퍼스 자체로 BPE 토크나이저를 새로 학습하고, 그 위에 소형 Transformer를 분류 목적으로
    처음부터 학습시킨다. 이 Teacher는 배포되지 않고 지식증류로 Student(ONNX)에 지식을 넘긴다."""
    try:
        import torch
        from tokenizers import ByteLevelBPETokenizer
        from transformers import BertConfig, BertForSequenceClassification
    except Exception as e:
        print(f"  [Teacher 스킵] 의존성 로드 실패: {e}")
        return None

    if not torch.cuda.is_available():
        print("  [Teacher 스킵] GPU 미탐지 — Student는 hard label로 직접 학습합니다.")
        return None

    device = torch.device("cuda")
    max_len = 48 if fast else 96
    vocab_size = 2000 if fast else 6000

    print("  URL 전용 BPE 토크나이저 학습 중...")
    corpus_path = _cache_path("teacher_corpus.txt")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for u in train_urls:
            f.write(u.lower() + "\n")
    tok_dir = os.path.join(DATA_DIR, "teacher_tokenizer")
    os.makedirs(tok_dir, exist_ok=True)
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(files=[corpus_path], vocab_size=vocab_size, min_frequency=2,
                     special_tokens=["<pad>", "<unk>", "<cls>", "<sep>"])
    tokenizer.save_model(tok_dir)
    pad_id, cls_id, sep_id = (tokenizer.token_to_id(t) for t in ("<pad>", "<cls>", "<sep>"))

    def encode_batch(urls):
        ids_list = []
        for u in urls:
            ids = tokenizer.encode(u.lower()).ids[: max_len - 2]
            ids = [cls_id] + ids + [sep_id]
            ids = ids + [pad_id] * (max_len - len(ids))
            ids_list.append(ids)
        return torch.tensor(ids_list, dtype=torch.long)

    config = BertConfig(
        vocab_size=tokenizer.get_vocab_size(), hidden_size=256 if fast else 384,
        num_hidden_layers=2 if fast else 6, num_attention_heads=4,
        intermediate_size=512 if fast else 1024, max_position_embeddings=max_len,
        pad_token_id=pad_id, num_labels=2,
    )
    model = BertForSequenceClassification(config).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)

    epochs = 1 if fast else 3
    batch_size = 256
    n = len(train_urls)
    labels_t_full = torch.tensor(train_labels, dtype=torch.long)
    print(f"  Teacher 학습: {n:,}건 x {epochs} epoch "
          f"(batch={batch_size}, max_len={max_len}, layers={config.num_hidden_layers}, vocab={vocab_size})")
    model.train()
    t0 = time.time()
    for ep in range(epochs):
        perm = np.random.RandomState(SEED + ep).permutation(n)
        total_loss = 0.0
        for bi in range(0, n, batch_size):
            idx = perm[bi:bi + batch_size]
            batch_urls = [train_urls[i] for i in idx]
            x = encode_batch(batch_urls).to(device)
            y = labels_t_full[idx].to(device)
            attn = (x != pad_id).long()
            out = model(input_ids=x, attention_mask=attn, labels=y)
            optim.zero_grad()
            out.loss.backward()
            optim.step()
            total_loss += out.loss.item() * len(idx)
        print(f"    epoch {ep+1}/{epochs}  loss={total_loss/n:.4f}  ({time.time()-t0:.0f}s 경과)")
    model.eval()

    def predict_proba(urls, bs=512):
        probs = []
        with torch.no_grad():
            for bi in range(0, len(urls), bs):
                x = encode_batch(urls[bi:bi + bs]).to(device)
                attn = (x != pad_id).long()
                logits = model(input_ids=x, attention_mask=attn).logits
                p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                probs.append(p)
        return np.concatenate(probs)

    return {"predict_proba": predict_proba}


# --------------------------------------------------------------------------
# 7. Student — Char-CNN. Teacher가 있으면 지식증류, 없으면 hard label 직접학습
# --------------------------------------------------------------------------

def build_char_cnn(fast: bool):
    import torch
    import torch.nn as nn

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            embed_dim = 48 if fast else 64
            num_filters = 96 if fast else 256
            kernel_sizes = (3, 4, 5, 6)
            self.embed = nn.Embedding(len(CHAR_VOCAB) + 1, embed_dim, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, k, padding=k // 2) for k in kernel_sizes])
            self.fc1 = nn.Linear(num_filters * len(kernel_sizes), 128)
            self.dropout = nn.Dropout(0.3)
            self.fc2 = nn.Linear(128, 2)

        def forward(self, x):
            e = self.embed(x).transpose(1, 2)
            # torch.amax는 opset13 ONNX export에서 지원되지 않아 torch.max(...)[0](ReduceMax)로 대체
            pooled = [torch.max(torch.relu(conv(e)), dim=2)[0] for conv in self.convs]
            h = torch.cat(pooled, dim=1)
            h = self.dropout(torch.relu(self.fc1(h)))
            return self.fc2(h)

    return _Net()


def train_student(train_urls, train_labels, teacher, fast: bool):
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_char_cnn(fast).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)

    n = len(train_urls)
    x_ids = torch.tensor([encode_chars(u) for u in train_urls], dtype=torch.long)
    y = torch.tensor(train_labels, dtype=torch.long)

    teacher_probs = None
    if teacher is not None:
        print("  Teacher → Student 지식증류용 soft label 생성 중...")
        teacher_probs = torch.tensor(teacher["predict_proba"](train_urls), dtype=torch.float32)

    epochs = 2 if fast else 6
    batch_size = 512
    T = 2.0
    alpha = 0.5 if teacher_probs is not None else 0.0
    print(f"  Student(Char-CNN) 학습: {n:,}건 x {epochs} epoch "
          f"({'지식증류(teacher soft label)' if teacher_probs is not None else 'hard label 직접학습'})")
    model.train()
    t0 = time.time()
    for ep in range(epochs):
        perm = np.random.RandomState(SEED + 100 + ep).permutation(n)
        total_loss = 0.0
        for bi in range(0, n, batch_size):
            idx = perm[bi:bi + batch_size]
            xb = x_ids[idx].to(device)
            yb = y[idx].to(device)
            logits = model(xb)
            hard_loss = F.cross_entropy(logits, yb)
            if teacher_probs is not None:
                tp = teacher_probs[idx].to(device).clamp(1e-4, 1 - 1e-4)
                teacher_logp = torch.stack([1 - tp, tp], dim=1).log()
                soft_loss = F.kl_div(F.log_softmax(logits / T, dim=1), F.softmax(teacher_logp / T, dim=1),
                                      reduction="batchmean") * (T * T)
                loss = alpha * soft_loss + (1 - alpha) * hard_loss
            else:
                loss = hard_loss
            optim.zero_grad()
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(idx)
        print(f"    epoch {ep+1}/{epochs}  loss={total_loss/n:.4f}  ({time.time()-t0:.0f}s 경과)")
    model.eval()
    return model, device


def export_student_onnx(model, path):
    import torch

    class _Export(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, x):
            probs = torch.softmax(self.base(x), dim=1)
            return probs[:, 1:2]

    wrapper = _Export(model.cpu()).eval()
    dummy = torch.zeros((1, MAX_URL_CHARS), dtype=torch.long)
    torch.onnx.export(
        wrapper, dummy, path, input_names=["input"], output_names=["prob"],
        dynamic_axes={"input": {0: "batch"}, "prob": {0: "batch"}}, opset_version=13,
    )


def student_predict_proba(model, device, urls, bs=1024):
    import torch
    probs = []
    model = model.to(device)
    with torch.no_grad():
        for bi in range(0, len(urls), bs):
            batch = urls[bi:bi + bs]
            x = torch.tensor([encode_chars(u) for u in batch], dtype=torch.long).to(device)
            p = torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()
            probs.append(p)
    return np.concatenate(probs) if probs else np.array([])


# --------------------------------------------------------------------------
# 8. GBDT(LightGBM) + OOF 스태킹 메타러너 + 확률보정 + 컨포멀 보정 + 임계값
# --------------------------------------------------------------------------

def train_gbdt_oof(X_pool, y_pool, k=5, seed=SEED):
    """5-fold OOF: 각 fold의 검증 구간은 그 fold를 제외한 나머지로 학습된 모델이 예측한다
    (자기 자신을 학습에 쓴 모델로 예측하지 않음) — 메타러너가 편향 없는 입력을 받게 하기 위함."""
    import lightgbm as lgb

    n = len(y_pool)
    oof = np.zeros(n)
    kf_idx = np.arange(n)
    rng = np.random.RandomState(seed)
    rng.shuffle(kf_idx)
    folds = np.array_split(kf_idx, k)
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        clf = lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.08,
                                  class_weight="balanced", random_state=seed, verbose=-1)
        clf.fit(X_pool[train_idx], y_pool[train_idx])
        oof[val_idx] = clf.predict_proba(X_pool[val_idx])[:, 1]

    final_clf = lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.08,
                                    class_weight="balanced", random_state=seed, verbose=-1)
    final_clf.fit(X_pool, y_pool)
    return final_clf, oof


def pick_threshold_at_fpr(y_true, scores, target_fpr):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y_true, scores)
    idx = np.searchsorted(fpr, target_fpr, side="right")
    idx = min(max(idx, 0), len(thr) - 1)
    return float(thr[idx]), float(tpr[idx]), float(fpr[idx])


def main():
    args = parse_args()
    fast = not args.full
    print(f"=== train.py 시작 (mode={'FAST' if fast else 'FULL'}) ===")

    cache = _cache_path("dataset_built.pkl")
    if os.path.exists(cache) and not args.rebuild:
        dataset = pd.read_pickle(cache)
        print(f"[1-2/9] 캐시된 데이터셋 재사용: {len(dataset):,}건 (--rebuild로 재수집 가능)")
    else:
        dataset = build_dataset(fast)
        dataset.to_pickle(cache)

    print("[3/9] 시간분할(TESSERACT) 중...")
    train_pool, held_out_test, time_based = time_group_split(dataset, test_frac=0.2)
    print(f"  train_pool={len(train_pool):,}건  held_out_test={len(held_out_test):,}건  "
          f"(시간분할={'예' if time_based else '아니오(데이터부족→무작위 폴백)'})")
    train_pool.to_pickle(_cache_path("train_pool.pkl"))
    held_out_test.to_pickle(_cache_path("held_out_test.pkl"))

    dev_train, dev_val = group_safe_split(train_pool, frac_a=0.7, seed=SEED)
    stack_fit, calib = group_safe_split(dev_val, frac_a=0.6, seed=SEED + 1)
    print(f"  dev_train={len(dev_train):,}  stack_fit={len(stack_fit):,}  calib={len(calib):,}")

    print("[4/9] DGA n-gram 언어모델 학습 중...")
    benign_hosts = [split_url(u)[1] for u in train_pool[train_pool.label == 0].url]
    chars, logprob = train_dga_lm(benign_hosts)
    np.savez(os.path.join(ARTIFACTS_DIR, "ngram_lm.npz"), chars=np.array(chars), logprob=logprob)
    sql._dga_scorer["fn"] = make_dga_scorer(chars, logprob)  # 이후 모든 feature_vector() 호출에 반영

    print("[5/9] GBDT(LightGBM) 5-fold OOF 학습 중...")
    stack_pool = pd.concat([dev_train, stack_fit], ignore_index=True)  # GBDT 학습+OOF용 풀
    X_stack = featurize(stack_pool.url.tolist())
    y_stack = stack_pool.label.values
    final_gbdt, gbdt_oof = train_gbdt_oof(X_stack, y_stack, k=5)
    n_dev_train = len(dev_train)
    gbdt_prob_stack_fit = gbdt_oof[n_dev_train:]  # stack_fit 구간의 OOF gbdt 확률
    X_calib = featurize(calib.url.tolist())
    gbdt_prob_calib = final_gbdt.predict_proba(X_calib)[:, 1]

    print("[6/9] Teacher(URL-BPE Transformer) 파인튜닝 시도...")
    teacher = None
    try:
        teacher = train_teacher(dev_train.url.tolist(), dev_train.label.tolist(), fast)
    except Exception as e:
        print(f"  [Teacher 실패] {e} — Student는 hard label로 직접 학습합니다")

    print("[7/9] Student(Char-CNN) 학습 및 지식증류...")
    student_model, device = None, None
    try:
        student_model, device = train_student(dev_train.url.tolist(), dev_train.label.tolist(), teacher, fast)
        export_student_onnx(student_model, os.path.join(ARTIFACTS_DIR, "student.onnx"))
        student_prob_stack_fit = student_predict_proba(student_model, device, stack_fit.url.tolist())
        student_prob_calib = student_predict_proba(student_model, device, calib.url.tolist())
    except Exception as e:
        print(f"  [Student 실패] {e} — GBDT 단독으로 서빙합니다 (student.onnx 미생성)")
        student_prob_stack_fit = None
        student_prob_calib = None

    print("[8/9] OOF 스태킹 메타러너 + isotonic 보정 + 저FPR 임계값 산출...")
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression

    if student_prob_stack_fit is not None:
        Xs = np.column_stack([student_prob_stack_fit, gbdt_prob_stack_fit])
        meta_learner = LogisticRegression(class_weight="balanced", max_iter=1000)
        meta_learner.fit(Xs, stack_fit.label.values)
        raw_calib = meta_learner.predict_proba(np.column_stack([student_prob_calib, gbdt_prob_calib]))[:, 1]
    else:
        meta_learner = None
        raw_calib = gbdt_prob_calib

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw_calib, calib.label.values)
    calibrated_calib = calibrator.predict(raw_calib)

    thr_block, tpr_block, fpr_block = pick_threshold_at_fpr(calib.label.values, calibrated_calib, target_fpr=0.001)
    thr_warn, tpr_warn, fpr_warn = pick_threshold_at_fpr(calib.label.values, calibrated_calib, target_fpr=0.02)
    print(f"  threshold_block={thr_block:.3f} (FPR={fpr_block:.4f}, TPR={tpr_block:.3f})")
    print(f"  threshold_warn ={thr_warn:.3f} (FPR={fpr_warn:.4f}, TPR={tpr_warn:.3f})")

    correct_mask = (calibrated_calib >= 0.5).astype(int) == calib.label.values
    confidences = np.maximum(calibrated_calib, 1 - calibrated_calib)
    cal_confidences = confidences[correct_mask] if correct_mask.sum() > 20 else confidences
    np.savez(os.path.join(ARTIFACTS_DIR, "conformal.npz"), cal_confidences=cal_confidences)

    import joblib
    joblib.dump({
        "model": final_gbdt, "meta_learner": meta_learner, "calibrator": calibrator,
        "feature_names": FEATURE_NAMES,
    }, os.path.join(ARTIFACTS_DIR, "gbdt.joblib"))

    meta = {
        "threshold_block": thr_block, "threshold_warn": thr_warn, "abstain_p": 0.05,
        "trained_mode": "FAST" if fast else "FULL", "time_based_split": bool(time_based),
        "has_student": student_prob_stack_fit is not None, "has_teacher_distillation": teacher is not None,
        "calib_fpr_at_block": fpr_block, "calib_tpr_at_block": tpr_block,
        "calib_fpr_at_warn": fpr_warn, "calib_tpr_at_warn": tpr_warn,
        "dataset_size": len(dataset), "train_pool_size": len(train_pool), "held_out_test_size": len(held_out_test),
    }
    with open(os.path.join(ARTIFACTS_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[9/9] artifacts/ 저장 완료:")
    for name in ["student.onnx", "gbdt.joblib", "ngram_lm.npz", "conformal.npz", "meta.json"]:
        p = os.path.join(ARTIFACTS_DIR, name)
        exists = "✅" if os.path.exists(p) else "⛔(미생성)"
        print(f"    {exists} {name}")
    print("\n=== train.py 완료 — python3 evaluate.py 로 논문 대비 성능 리포트를 생성하세요 ===")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true", help="전체 규모로 학습 (기본은 FAST 검증 모드)")
    p.add_argument("--rebuild", action="store_true", help="캐시된 데이터셋을 무시하고 다시 수집")
    return p.parse_args()


if __name__ == "__main__":
    main()
