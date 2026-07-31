# 안심 QR 렌즈 — 평가 리포트

학습 모드: **FULL**  ·  시간분할 적용: **예**  ·  Teacher 증류: **예**  ·  학습 데이터 300,000건 (train_pool 278,289 / held_out_test 21,711)


> **데이터 구성 참고**: held_out_test는 악성 4,552 / 정상 17,159건으로 실제로는 악성 쪽이 더 많다. URLhaus/PhishTank는 '현재 활성 상태인 최신 악성 URL' 피드라 최근 날짜에 쏠리는 반면, 정상 도메인(Tranco)은 진짜 등록·재확인 날짜를 몰라 관측 기간에 균등분산으로 근사했기 때문이다. 실서비스 스캔 트래픽은 반대로 정상이 압도적으로 많으므로, 이 리포트의 저FPR 지표(§3)가 accuracy·F1보다 실제 배포 성능을 더 정직하게 대변한다.


## 1. 참고 논문 baseline 재현 vs 본 시스템

| 지표 | 참고 논문(주장) | Baseline 재현·무작위분할 | Baseline 재현·시간분할(정직) | 본 시스템·시간분할 |
|---|---|---|---|---|
| Accuracy | 91.43 | 88.42 | 83.95 | 93.37 |
| F1-Score | 87.38 | 83.56 | 62.38 | 83.31 |

> 무작위분할 → 시간분할로 바꾸는 것만으로 baseline 성능이 얼마나 빠지는지가 참고 논문 평가방법론의 한계를 보여준다. 본 시스템은 baseline과 **동일한 시간분할**에서 측정되었다.


## 2. TESSERACT 시간분할 평가 (AUT)

- AUT(F1, N=10 시간버킷) baseline = **0.744**
- AUT(F1, N=10 시간버킷) 본 시스템 = **0.870**
- 1.0에 가까울수록 시간이 지나도 성능이 유지된다는 뜻(Concept drift에 강함).
- 양성(악성) 샘플이 없어 계산에서 제외된 시간버킷 7개 (정상 도메인 날짜를 균등분산으로 근사한 데이터 한계 — §데이터 구성 참고).


## 3. 저FPR 운영점 (금융 환경에서 유일하게 의미 있는 지표)

| FPR | Baseline TPR | 본 시스템 TPR |
|---|---|---|
| 1.00% | 43.1% | 71.7% |
| 0.10% | 27.6% | 65.2% |
| 0.01% | 16.5% | 49.1% |

ROC-AUC: baseline 0.8785 vs 본 시스템 0.9794  
PR-AUC : baseline 0.7618 vs 본 시스템 0.9339  
ECE(보정오차) : baseline 0.0707 vs 본 시스템 0.0476


## 4. 적대적 강건성 — 브랜드 위조 공격 6종

| 공격 유형 | Baseline 탐지율 | Tier1(ML)만 탐지율 | 본 시스템(Tier0+1) 탐지율 |
|---|---|---|---|
| combosquat | 100.0% | 100.0% | 100.0% |
| encoding_obfuscation | 88.2% | 100.0% | 100.0% |
| homoglyph | 42.5% | 94.7% | 100.0% |
| open_redirect | 100.0% | 100.0% | 100.0% |
| subdomain_wrap | 100.0% | 100.0% | 100.0% |
| typosquat | 44.2% | 73.2% | 100.0% |

**전체 Attack Success Rate**: baseline 20.8%  ·  Tier1만 5.3%  ·  **본 시스템(Tier0 포함) 0.0%**


## 5. Ablation — 무엇이 얼마나 기여했나

| 단계 | F1(시간분할 held_out_test) |
|---|---|
| 1_논문재현(9특징+RF, 시간분할) | 62.38 |
| 2_+확장특징(50여종) | 83.14 |
| 3_+LightGBM(전처리+확장특징) | 83.62 |
| 4_+Student스태킹(증류) | 82.07 |
| 5_+Tier0(화이트리스트/브랜드위조) | 71.83 |

## 6. 외부 벤치마크 일반화 평가 (Mendeley Web Phishing Dataset)

학습 피드(URLhaus/OpenPhish/PhishTank/KISA/Tranco)와 전혀 겹치지 않는 완전 외부 공개 데이터셋 11,430건(legitimate 5,715 / phishing 5,715)으로, 학습에 전혀 사용하지 않고 순수 held-out 평가만 수행했다.

| 구성 | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Tier1(ML)만 | 81.79 | 81.18 | 0.9022 |
| Tier0+1(본 시스템) | 79.91 | 79.92 | — |

> 이 데이터셋의 87개 사전추출 특징(웹페이지 콘텐츠·WHOIS 기반)은 쓰지 않았다 — 본 시스템은 URL 문자열만으로 자체 특징을 추출하므로 url·정답 라벨만 재사용했다. 자체 학습 피드로 자체를 검증하는 순환을 피하고, 완전히 다른 도메인 분포에서도 성능이 유지되는지를 보여주기 위한 지표다.


## 7. 지연시간

- p50 49.98ms  ·  p95 87.09ms  ·  p99 100.42ms  ·  평균 52.26ms


## 참고

- 시간분할·저FPR 지표: Pendlebury et al., *TESSERACT*, USENIX Security 2019
- 컨포멀 판단보류: Jordaney et al., *Transcend*, USENIX Security 2017 / Barbero et al., *Transcendent*, USENIX Security 2022
- URL 전용 BPE+Transformer: Maneriker et al., *URLTran*, RAID 2021
- 콤보스쿼팅: Kintis et al., CCS 2017  ·  호모글리프: Woodbridge et al., 2018
- 지식증류: Hinton et al., 2015
