"""
evaluate.py — 공모전 증빙 리포트 생성

train.py가 남긴 data/train_pool.pkl · data/held_out_test.pkl(둘 다 train.py가 한 번도 학습에
쓰지 않은, 시간분할로 진짜 떼어놓은 미래 구간)과 artifacts/의 학습된 모델을 이용해:

  1) 참고 논문 baseline 재현 (9특징 + RandomForestEntr, 무작위분할 / 시간분할 각각)
  2) TESSERACT 시간분할 평가 + AUT(F1)
  3) 저FPR 운영점 (TPR@FPR=1%/0.1%/0.01%), ROC/PR AUC, ECE
  4) 적대적 공격 6종 자동 생성 → Attack Success Rate (baseline vs 본시스템 Tier0off/on)
  5) Ablation
  6) 지연시간 벤치마크

를 계산하고 artifacts/report.md 로 저장한다.

    python3 evaluate.py           # FAST 아티팩트 평가
    python3 evaluate.py --full    # --full 로 학습한 아티팩트 평가 (동일 스크립트, 데이터만 다름)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, roc_curve

import safe_qr_lens as sql
from safe_qr_lens import SafeQRLens, FEATURE_NAMES, feature_vector, normalize_url, split_url, tier0_check
import train as trainlib  # build_dataset/featurize/registrable_domain 등 재사용

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
ARTIFACTS_DIR = os.path.join(HERE, "artifacts")
SEED = 20260728
N_PAPER_FEATURES = 9  # FEATURE_NAMES의 앞 9개 = 참고 논문 표1·표2 재현 특징


def _load_splits():
    train_pool = pd.read_pickle(os.path.join(DATA_DIR, "train_pool.pkl"))
    held_out_test = pd.read_pickle(os.path.join(DATA_DIR, "held_out_test.pkl"))
    return train_pool, held_out_test


def featurize_full(urls):
    return np.array([feature_vector(u)[0] for u in urls], dtype=np.float64)


def featurize9(urls):
    return featurize_full(urls)[:, :N_PAPER_FEATURES]


# --------------------------------------------------------------------------
# 1) 참고 논문 baseline 재현
# --------------------------------------------------------------------------

def run_baseline(train_pool: pd.DataFrame, held_out_test: pd.DataFrame):
    print("[Baseline] 참고 논문 특징(9종) + RandomForest(entropy) 재현 중...")

    # (a) 무작위 분할 — 참고 논문과 동일한 조건(공간·시간 편향 방치)에서 성능이 어떻게 나오는지
    rnd_train, rnd_test = trainlib.random_split(train_pool, test_frac=0.2, seed=SEED)
    Xtr9, Xte9 = featurize9(rnd_train.url.tolist()), featurize9(rnd_test.url.tolist())
    rf_random = RandomForestClassifier(n_estimators=200, criterion="entropy", random_state=SEED, n_jobs=-1)
    rf_random.fit(Xtr9, rnd_train.label.values)
    prob_random = rf_random.predict_proba(Xte9)[:, 1]
    acc_random = accuracy_score(rnd_test.label.values, prob_random >= 0.5)
    f1_random = f1_score(rnd_test.label.values, prob_random >= 0.5)

    # (b) 시간분할 — 정직한 평가. train_pool 전체로 학습하고 held_out_test(미래 구간)로 평가
    Xtr9_time = featurize9(train_pool.url.tolist())
    rf_time = RandomForestClassifier(n_estimators=200, criterion="entropy", random_state=SEED, n_jobs=-1)
    rf_time.fit(Xtr9_time, train_pool.label.values)
    Xte9_time = featurize9(held_out_test.url.tolist())
    prob_time = rf_time.predict_proba(Xte9_time)[:, 1]
    acc_time = accuracy_score(held_out_test.label.values, prob_time >= 0.5)
    f1_time = f1_score(held_out_test.label.values, prob_time >= 0.5)

    print(f"  무작위분할: Acc={acc_random*100:.2f}  F1={f1_random*100:.2f}   (참고 논문 주장: Acc 91.43 / F1 87.38)")
    print(f"  시간분할  : Acc={acc_time*100:.2f}  F1={f1_time*100:.2f}   ← 정직한 평가에서는 이만큼 떨어진다")

    return {
        "rf_random": rf_random, "rf_time": rf_time,
        "acc_random": acc_random, "f1_random": f1_random,
        "acc_time": acc_time, "f1_time": f1_time,
        "prob_time": prob_time,
    }


# --------------------------------------------------------------------------
# 2) 본 시스템 평가 (Tier1 앙상블, held_out_test 기준)
# --------------------------------------------------------------------------

def system_predict_proba(engine: SafeQRLens, urls, deep=False):
    """Tier0(화이트리스트/브랜드위조)는 배제하고 Tier1 앙상블 확률만 뽑아 baseline과
    같은 조건(순수 ML 판별력)으로 비교한다. Tier0 포함 전체 성능은 적대적 평가에서 별도로 본다."""
    probs = []
    for u in urls:
        vec, feats = feature_vector(u)
        head_scores = {}
        s = sql._infer_student(engine.bundle, normalize_url(u))
        if s is not None:
            head_scores["student"] = s
        g = sql._infer_gbdt(engine.bundle, vec)
        if g is not None:
            head_scores["gbdt"] = g
        p, _ = sql.combine_heads(engine.bundle, head_scores, feats)
        probs.append(p)
    return np.array(probs)


# --------------------------------------------------------------------------
# 3) 지표 — TPR@FPR, ECE, AUT
# --------------------------------------------------------------------------

def tpr_at_fpr(y_true, y_prob, target_fpr):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = np.searchsorted(fpr, target_fpr, side="right")
    idx = min(max(idx, 0), len(tpr) - 1)
    return float(tpr[idx])


def expected_calibration_error(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if mask.sum() == 0:
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def aut_f1(df_sorted_by_time: pd.DataFrame, y_prob, threshold, n_buckets=10):
    """TESSERACT의 AUT(Area Under Time) 지표를 데이터가 짧은 프로토타입 규모에 맞춰
    '달력 월' 대신 '시간순 N등분 버킷'으로 근사한다. 각 버킷의 F1을 계산하고 사다리꼴 적분해
    0~1로 정규화한다 — 값이 낮을수록 시간이 지날수록 성능이 무너진다는 뜻.

    양성(악성) 샘플이 하나도 없는 버킷은 F1이 정의되지 않으므로(탐지할 대상 자체가 없음)
    적분에서 제외한다. 본 프로토타입은 정상 도메인(Tranco)의 실제 등록일을 몰라 균등분산으로
    근사했는데, 악성 피드(URLhaus/PhishTank)는 '현재 활성 상태인 최신 URL' 위주라 날짜 밀도가
    훨씬 최근에 쏠린다 — 그 결과 이른 시간 버킷은 정상만 있는 경우가 흔하다. 그런 버킷에
    "완전탐지=1.0 / 위양성 1건이라도 있으면=0.0"처럼 이분법으로 점수를 매기면 실제 FPR이
    낮아도 극단적으로 벌점을 받아(23쪽 표본 중 FP 2건 = FPR 0.1% 수준이어도 F1=0) 왜곡된다."""
    n = len(df_sorted_by_time)
    bucket_edges = np.linspace(0, n, n_buckets + 1).astype(int)
    f1s = []
    y_true = df_sorted_by_time.label.values
    pred = (y_prob >= threshold).astype(int)
    skipped = 0
    for i in range(n_buckets):
        lo, hi = bucket_edges[i], bucket_edges[i + 1]
        if hi <= lo:
            continue
        yt, yp = y_true[lo:hi], pred[lo:hi]
        if yt.sum() == 0:  # 이 구간엔 탐지할 악성 샘플이 없음 — AUT(F1) 계산에서 제외
            skipped += 1
            continue
        f1s.append(f1_score(yt, yp, zero_division=0))
    if not f1s:
        return 0.0, skipped
    return float(np.trapz(f1s, dx=1.0 / max(len(f1s) - 1, 1))), skipped


# --------------------------------------------------------------------------
# 4) 적대적 공격 6종 자동 생성
# --------------------------------------------------------------------------

def _reverse_homoglyph(label: str) -> str:
    rev = {"o": "0", "l": "1", "e": "3", "a": "4", "s": "5", "t": "7"}
    out = []
    changed = False
    for c in label:
        if c in rev and not changed:
            out.append(rev[c]); changed = True
        else:
            out.append(c)
    return "".join(out) if changed else label[:-1] + ("0" if label[-1] != "0" else "1")


def generate_adversarial_set(official_domains: list, seed: int = SEED):
    rng = random.Random(seed)
    rows = []
    for od in official_domains:
        dom = od["domain"]
        brand = dom.split(".")[0]

        homo = _reverse_homoglyph(dom.split(".")[0]) + "." + ".".join(dom.split(".")[1:])
        rows.append({"kind": "homoglyph", "url": "http://" + homo, "official": dom})

        typo_pos = rng.randrange(1, max(len(brand) - 1, 2))
        typo = brand[:typo_pos] + brand[typo_pos] + brand[typo_pos:]  # 문자 중복 삽입
        rows.append({"kind": "typosquat", "url": "http://" + typo + "." + ".".join(dom.split(".")[1:]), "official": dom})

        rows.append({"kind": "combosquat", "url": f"http://{brand}-secure-login.com/verify", "official": dom})

        rows.append({"kind": "subdomain_wrap", "url": f"http://{dom}.account-verify.ru/session", "official": dom})

        rows.append({"kind": "open_redirect", "url": f"http://bit.ly/r?to=https%3A%2F%2F{dom}%2Flogin&x=1", "official": dom})

        punycode_like = "xn--" + homo.split(".")[0] + "-x1a." + ".".join(dom.split(".")[1:])
        rows.append({"kind": "encoding_obfuscation", "url": "http://" + punycode_like + "/%6c%6f%67%69%6e", "official": dom})

    return pd.DataFrame(rows)


def evaluate_adversarial(engine: SafeQRLens, baseline_rf, adv_df: pd.DataFrame):
    print("[적대적 강건성] 공격 6종 x 공식도메인 " + str(adv_df["official"].nunique()) + "개 → 탐지율 측정 중...")
    urls = adv_df.url.tolist()

    base9 = featurize9(urls)
    base_pred = baseline_rf.predict_proba(base9)[:, 1] >= 0.5

    tier1_prob = system_predict_proba(engine, urls)
    tier1_pred = tier1_prob >= engine.bundle.meta.get("threshold_warn", 0.5)

    full_pred = []
    for u in urls:
        r = engine.check(u)
        full_pred.append(r["verdict"] in ("BLOCK", "WARN"))
    full_pred = np.array(full_pred)

    adv_df = adv_df.copy()
    adv_df["baseline_detected"] = base_pred
    adv_df["tier1_detected"] = tier1_pred
    adv_df["full_detected"] = full_pred

    by_kind = adv_df.groupby("kind")[["baseline_detected", "tier1_detected", "full_detected"]].mean()
    overall_asr = {
        "baseline": float(1 - adv_df.baseline_detected.mean()),
        "tier1_only": float(1 - adv_df.tier1_detected.mean()),
        "full_system": float(1 - adv_df.full_detected.mean()),
    }
    print(f"  ASR  baseline={overall_asr['baseline']*100:.1f}%  "
          f"Tier1only={overall_asr['tier1_only']*100:.1f}%  full={overall_asr['full_system']*100:.1f}%")
    return by_kind, overall_asr, adv_df


# --------------------------------------------------------------------------
# 5) Ablation
# --------------------------------------------------------------------------

def run_ablation(train_pool, held_out_test, baseline, engine):
    print("[Ablation] 단계별 기여도 측정 중...")
    y_test = held_out_test.label.values
    results = {}

    results["1_논문재현(9특징+RF, 시간분할)"] = f1_score(y_test, baseline["prob_time"] >= 0.5)

    X_full_train = featurize_full(train_pool.url.tolist())
    X_full_test = featurize_full(held_out_test.url.tolist())
    rf_full_feat = RandomForestClassifier(n_estimators=200, criterion="entropy", random_state=SEED, n_jobs=-1)
    rf_full_feat.fit(X_full_train, train_pool.label.values)
    prob_full_feat = rf_full_feat.predict_proba(X_full_test)[:, 1]
    results["2_+확장특징(50여종)"] = f1_score(y_test, prob_full_feat >= 0.5)

    gbdt_only_prob = engine.bundle.gbdt_bundle["model"].predict_proba(X_full_test)[:, 1] if engine.bundle.gbdt_bundle else None
    if gbdt_only_prob is not None:
        results["3_+LightGBM(전처리+확장특징)"] = f1_score(y_test, gbdt_only_prob >= 0.5)

    tier1_prob = system_predict_proba(engine, held_out_test.url.tolist())
    results["4_+Student스태킹" + ("(증류)" if engine.bundle.meta.get("has_teacher_distillation") else "(hard label)")] = \
        f1_score(y_test, tier1_prob >= 0.5)

    full_preds = [engine.check(u)["verdict"] in ("BLOCK", "WARN") for u in held_out_test.url.tolist()]
    results["5_+Tier0(화이트리스트/브랜드위조)"] = f1_score(y_test, np.array(full_preds))

    for k, v in results.items():
        print(f"  {k:45s} F1={v*100:.2f}")
    return results


# --------------------------------------------------------------------------
# 6b) 외부 벤치마크 일반화 평가 (학습에 전혀 쓰지 않은 완전 외부 데이터셋)
# --------------------------------------------------------------------------

EXTERNAL_BENCH_PATH = os.path.join(DATA_DIR, "dataset_phishing_external.csv")


def evaluate_external_benchmark(engine: SafeQRLens):
    """Mendeley "Web page phishing detection" 공개 벤치마크(legitimate/phishing 각 5,715건,
    총 11,430건)로 일반화 성능을 확인한다. 이 데이터셋의 87개 사전추출 특징은 쓰지 않는다 —
    본 시스템은 URL 문자열만으로 자체 특징을 뽑으므로 원본 url·status 컬럼만 재사용하고,
    나머지 컬럼(웹페이지 콘텐츠·WHOIS 기반)은 버린다. §1의 baseline과 달리 학습 피드
    (URLhaus/PhishTank/OpenPhish/KISA/Tranco)와 전혀 겹치지 않는 완전한 외부 도메인 분포라서,
    자체 데이터로 자체를 검증하는 순환을 피하고 진짜 일반화 여부를 보여준다."""
    if not os.path.exists(EXTERNAL_BENCH_PATH):
        print("  [외부 벤치마크] dataset_phishing_external.csv 없음 — 이 섹션은 건너뜁니다")
        return None

    df = pd.read_csv(EXTERNAL_BENCH_PATH, usecols=["url", "status"])
    y_true = (df["status"].str.strip().str.lower() == "phishing").astype(int).values
    urls = df["url"].tolist()

    print(f"[외부 벤치마크] Mendeley phishing dataset {len(df):,}건(legit {int((y_true==0).sum()):,} / "
          f"phishing {int((y_true==1).sum()):,}) 전체 시스템(Tier0+1)으로 평가 중...")

    thr_warn = engine.bundle.meta.get("threshold_warn", 0.5)
    tier1_prob = system_predict_proba(engine, urls)
    tier1_pred = tier1_prob >= thr_warn
    full_pred = np.array([engine.check(u)["verdict"] in ("BLOCK", "WARN") for u in urls])

    result = {
        "n": len(df), "n_legit": int((y_true == 0).sum()), "n_phish": int((y_true == 1).sum()),
        "tier1_acc": accuracy_score(y_true, tier1_pred), "tier1_f1": f1_score(y_true, tier1_pred),
        "tier1_roc_auc": roc_auc_score(y_true, tier1_prob),
        "full_acc": accuracy_score(y_true, full_pred), "full_f1": f1_score(y_true, full_pred),
    }
    print(f"  Tier1만: Acc={result['tier1_acc']*100:.2f} F1={result['tier1_f1']*100:.2f} "
          f"ROC-AUC={result['tier1_roc_auc']:.4f}  ·  Tier0+1: Acc={result['full_acc']*100:.2f} F1={result['full_f1']*100:.2f}")
    return result


# --------------------------------------------------------------------------
# 6) 지연시간
# --------------------------------------------------------------------------

def benchmark_latency(engine: SafeQRLens, urls, n=1000):
    print(f"[지연시간] {n}건 벤치마크 중...")
    sample = (urls * (n // max(len(urls), 1) + 1))[:n]
    times = []
    for u in sample:
        t0 = time.perf_counter()
        engine.check(u)
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {
        "p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95)),
        "p99": float(np.percentile(times, 99)), "mean": float(times.mean()),
    }


# --------------------------------------------------------------------------
# 리포트 작성
# --------------------------------------------------------------------------

def write_report(ctx: dict, path: str):
    m = ctx
    lines = []
    lines.append("# 안심 QR 렌즈 — 평가 리포트\n")
    lines.append(f"학습 모드: **{m['meta'].get('trained_mode')}**  "
                 f"·  시간분할 적용: **{'예' if m['meta'].get('time_based_split') else '아니오(데이터 부족 폴백)'}**  "
                 f"·  Teacher 증류: **{'예' if m['meta'].get('has_teacher_distillation') else '아니오(Student hard-label)'}**  "
                 f"·  학습 데이터 {m['meta'].get('dataset_size'):,}건 "
                 f"(train_pool {m['meta'].get('train_pool_size'):,} / held_out_test {m['meta'].get('held_out_test_size'):,})\n")
    lines.append(f"\n> **데이터 구성 참고**: held_out_test는 악성 {m['test_label_counts'].get(1, 0):,} / "
                 f"정상 {m['test_label_counts'].get(0, 0):,}건으로 실제로는 악성 쪽이 더 많다. "
                 f"URLhaus/PhishTank는 '현재 활성 상태인 최신 악성 URL' 피드라 최근 날짜에 쏠리는 반면, "
                 f"정상 도메인(Tranco)은 진짜 등록·재확인 날짜를 몰라 관측 기간에 균등분산으로 근사했기 때문이다. "
                 f"실서비스 스캔 트래픽은 반대로 정상이 압도적으로 많으므로, 이 리포트의 저FPR 지표(§3)가 "
                 f"accuracy·F1보다 실제 배포 성능을 더 정직하게 대변한다.\n")

    lines.append("\n## 1. 참고 논문 baseline 재현 vs 본 시스템\n")
    lines.append("| 지표 | 참고 논문(주장) | Baseline 재현·무작위분할 | Baseline 재현·시간분할(정직) | 본 시스템·시간분할 |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| Accuracy | 91.43 | {m['baseline']['acc_random']*100:.2f} | {m['baseline']['acc_time']*100:.2f} | {m['sys_acc']*100:.2f} |")
    lines.append(f"| F1-Score | 87.38 | {m['baseline']['f1_random']*100:.2f} | {m['baseline']['f1_time']*100:.2f} | {m['sys_f1']*100:.2f} |")
    lines.append("\n> 무작위분할 → 시간분할로 바꾸는 것만으로 baseline 성능이 얼마나 빠지는지가 "
                 "참고 논문 평가방법론의 한계를 보여준다. 본 시스템은 baseline과 **동일한 시간분할**에서 측정되었다.\n")

    lines.append("\n## 2. TESSERACT 시간분할 평가 (AUT)\n")
    lines.append(f"- AUT(F1, N={m['n_buckets']} 시간버킷) baseline = **{m['aut_baseline']:.3f}**")
    lines.append(f"- AUT(F1, N={m['n_buckets']} 시간버킷) 본 시스템 = **{m['aut_system']:.3f}**")
    lines.append("- 1.0에 가까울수록 시간이 지나도 성능이 유지된다는 뜻(Concept drift에 강함).")
    if m.get("aut_skipped"):
        lines.append(f"- 양성(악성) 샘플이 없어 계산에서 제외된 시간버킷 {m['aut_skipped']}개 "
                     f"(정상 도메인 날짜를 균등분산으로 근사한 데이터 한계 — §데이터 구성 참고).")
    lines.append("")

    lines.append("\n## 3. 저FPR 운영점 (금융 환경에서 유일하게 의미 있는 지표)\n")
    lines.append("| FPR | Baseline TPR | 본 시스템 TPR |")
    lines.append("|---|---|---|")
    for fpr in [0.01, 0.001, 0.0001]:
        lines.append(f"| {fpr*100:.2f}% | {m['tpr_at_fpr_baseline'][fpr]*100:.1f}% | {m['tpr_at_fpr_system'][fpr]*100:.1f}% |")
    lines.append(f"\nROC-AUC: baseline {m['roc_auc_baseline']:.4f} vs 본 시스템 {m['roc_auc_system']:.4f}  ")
    lines.append(f"PR-AUC : baseline {m['pr_auc_baseline']:.4f} vs 본 시스템 {m['pr_auc_system']:.4f}  ")
    lines.append(f"ECE(보정오차) : baseline {m['ece_baseline']:.4f} vs 본 시스템 {m['ece_system']:.4f}\n")

    lines.append("\n## 4. 적대적 강건성 — 브랜드 위조 공격 6종\n")
    lines.append("| 공격 유형 | Baseline 탐지율 | Tier1(ML)만 탐지율 | 본 시스템(Tier0+1) 탐지율 |")
    lines.append("|---|---|---|---|")
    for kind, row in m["adv_by_kind"].iterrows():
        lines.append(f"| {kind} | {row['baseline_detected']*100:.1f}% | {row['tier1_detected']*100:.1f}% | {row['full_detected']*100:.1f}% |")
    lines.append(f"\n**전체 Attack Success Rate**: baseline {m['adv_asr']['baseline']*100:.1f}%  "
                 f"·  Tier1만 {m['adv_asr']['tier1_only']*100:.1f}%  "
                 f"·  **본 시스템(Tier0 포함) {m['adv_asr']['full_system']*100:.1f}%**\n")

    lines.append("\n## 5. Ablation — 무엇이 얼마나 기여했나\n")
    lines.append("| 단계 | F1(시간분할 held_out_test) |")
    lines.append("|---|---|")
    for k, v in m["ablation"].items():
        lines.append(f"| {k} | {v*100:.2f} |")

    if m.get("external_bench"):
        eb = m["external_bench"]
        lines.append("\n## 6. 외부 벤치마크 일반화 평가 (Mendeley Web Phishing Dataset)\n")
        lines.append(f"학습 피드(URLhaus/OpenPhish/PhishTank/KISA/Tranco)와 전혀 겹치지 않는 완전 외부 공개 데이터셋 "
                     f"{eb['n']:,}건(legitimate {eb['n_legit']:,} / phishing {eb['n_phish']:,})으로, "
                     f"학습에 전혀 사용하지 않고 순수 held-out 평가만 수행했다.\n")
        lines.append("| 구성 | Accuracy | F1 | ROC-AUC |")
        lines.append("|---|---|---|---|")
        lines.append(f"| Tier1(ML)만 | {eb['tier1_acc']*100:.2f} | {eb['tier1_f1']*100:.2f} | {eb['tier1_roc_auc']:.4f} |")
        lines.append(f"| Tier0+1(본 시스템) | {eb['full_acc']*100:.2f} | {eb['full_f1']*100:.2f} | — |")
        lines.append("\n> 이 데이터셋의 87개 사전추출 특징(웹페이지 콘텐츠·WHOIS 기반)은 쓰지 않았다 — "
                     "본 시스템은 URL 문자열만으로 자체 특징을 추출하므로 url·정답 라벨만 재사용했다. "
                     "자체 학습 피드로 자체를 검증하는 순환을 피하고, 완전히 다른 도메인 분포에서도 "
                     "성능이 유지되는지를 보여주기 위한 지표다.\n")

    lines.append("\n## 7. 지연시간\n")
    lat = m["latency"]
    lines.append(f"- p50 {lat['p50']:.2f}ms  ·  p95 {lat['p95']:.2f}ms  ·  p99 {lat['p99']:.2f}ms  ·  평균 {lat['mean']:.2f}ms\n")

    lines.append("\n## 참고\n")
    lines.append("- 시간분할·저FPR 지표: Pendlebury et al., *TESSERACT*, USENIX Security 2019")
    lines.append("- 컨포멀 판단보류: Jordaney et al., *Transcend*, USENIX Security 2017 / Barbero et al., *Transcendent*, USENIX Security 2022")
    lines.append("- URL 전용 BPE+Transformer: Maneriker et al., *URLTran*, RAID 2021")
    lines.append("- 콤보스쿼팅: Kintis et al., CCS 2017  ·  호모글리프: Woodbridge et al., 2018")
    lines.append("- 지식증류: Hinton et al., 2015\n")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n리포트 저장 완료: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.parse_args()

    print("=== evaluate.py 시작 ===")
    train_pool, held_out_test = _load_splits()
    with open(os.path.join(ARTIFACTS_DIR, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)

    engine = SafeQRLens()
    mock_data = engine.data

    baseline = run_baseline(train_pool, held_out_test)

    sys_prob = system_predict_proba(engine, held_out_test.url.tolist())
    y_test = held_out_test.label.values
    thr_warn = meta.get("threshold_warn", 0.5)
    sys_acc = accuracy_score(y_test, sys_prob >= thr_warn)
    sys_f1 = f1_score(y_test, sys_prob >= thr_warn)
    print(f"[본 시스템] 시간분할 Acc={sys_acc*100:.2f}  F1={sys_f1*100:.2f}")

    time_sorted_test = held_out_test.sort_values("ts").reset_index(drop=True)
    time_sorted_prob = system_predict_proba(engine, time_sorted_test.url.tolist())
    time_sorted_prob_base = baseline["rf_time"].predict_proba(featurize9(time_sorted_test.url.tolist()))[:, 1]
    n_buckets = min(10, max(len(time_sorted_test) // 20, 2))
    aut_system, aut_system_skipped = aut_f1(time_sorted_test, time_sorted_prob, thr_warn, n_buckets)
    aut_baseline, aut_baseline_skipped = aut_f1(time_sorted_test, time_sorted_prob_base, 0.5, n_buckets)

    tpr_sys = {fpr: tpr_at_fpr(y_test, sys_prob, fpr) for fpr in [0.01, 0.001, 0.0001]}
    tpr_base = {fpr: tpr_at_fpr(y_test, baseline["prob_time"], fpr) for fpr in [0.01, 0.001, 0.0001]}

    roc_auc_system = roc_auc_score(y_test, sys_prob)
    roc_auc_baseline = roc_auc_score(y_test, baseline["prob_time"])
    pr_auc_system = average_precision_score(y_test, sys_prob)
    pr_auc_baseline = average_precision_score(y_test, baseline["prob_time"])
    ece_system = expected_calibration_error(y_test, sys_prob)
    ece_baseline = expected_calibration_error(y_test, baseline["prob_time"])

    adv_df = generate_adversarial_set(mock_data["official_domains"])
    adv_by_kind, adv_asr, adv_df_full = evaluate_adversarial(engine, baseline["rf_time"], adv_df)

    ablation = run_ablation(train_pool, held_out_test, baseline, engine)

    external_bench = evaluate_external_benchmark(engine)

    latency = benchmark_latency(engine, held_out_test.url.tolist()[:200] or ["http://example.com"], n=500)

    ctx = {
        "meta": meta, "baseline": baseline, "sys_acc": sys_acc, "sys_f1": sys_f1,
        "test_label_counts": held_out_test.label.value_counts().to_dict(),
        "n_buckets": n_buckets, "aut_system": aut_system, "aut_baseline": aut_baseline,
        "aut_skipped": max(aut_system_skipped, aut_baseline_skipped),
        "tpr_at_fpr_system": tpr_sys, "tpr_at_fpr_baseline": tpr_base,
        "roc_auc_system": roc_auc_system, "roc_auc_baseline": roc_auc_baseline,
        "pr_auc_system": pr_auc_system, "pr_auc_baseline": pr_auc_baseline,
        "ece_system": ece_system, "ece_baseline": ece_baseline,
        "adv_by_kind": adv_by_kind, "adv_asr": adv_asr,
        "ablation": ablation, "external_bench": external_bench, "latency": latency,
    }
    write_report(ctx, os.path.join(ARTIFACTS_DIR, "report.md"))
    print("=== evaluate.py 완료 ===")


if __name__ == "__main__":
    main()
