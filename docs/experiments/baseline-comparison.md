# 상위 카테고리 분류: 기준 모델 vs 임베딩 모델

- 평가: 확인된 개인 레이블 757개, 5-fold × 3회 반복 (층화 분할)
- 학습 시 추가: 확인된 외부 영상 350개 (평가에는 사용하지 않음)
- 분류기: Logistic Regression(class_weight=balanced) 동일, 텍스트 표현만 다름

| 모델 | Macro-F1 | Weighted-F1 | Accuracy |
|---|---|---|---|
| majority (최빈 클래스) | 0.075 ± 0.000 | 0.445 ± 0.003 | 0.596 ± 0.002 |
| TF-IDF word 1-2gram + LR | 0.399 ± 0.052 | 0.702 ± 0.022 | 0.703 ± 0.022 |
| TF-IDF char 2-4gram + LR | 0.421 ± 0.070 | 0.743 ± 0.035 | 0.744 ± 0.032 |
| EmbeddingGemma + LR | 0.734 ± 0.074 | 0.881 ± 0.023 | 0.878 ± 0.026 |

임베딩 모델이 가장 좋은 기준 모델(TF-IDF char 2-4gram + LR)보다 Macro-F1이 높았던 fold: 15/15

## 카테고리별 F1

| 카테고리 | 개인 표본 | TF-IDF word 1-2gram + LR | TF-IDF char 2-4gram + LR | EmbeddingGemma + LR |
|---|---|---|---|---|
| Entertainment | 451 | 0.81 | 0.84 | 0.93 |
| Lifestyle & Culture | 143 | 0.65 | 0.71 | 0.86 |
| Sports | 71 | 0.57 | 0.69 | 0.80 |
| Politics | 21 | 0.60 | 0.69 | 0.91 |
| Tech & Science | 18 | 0.25 | 0.28 | 0.80 |
| Economy & Business | 17 | 0.37 | 0.49 | 0.84 |
| Health & Wellness | 16 | 0.51 | 0.38 | 0.66 |
| International & World | 8 | 0.33 | 0.21 | 0.76 |
| Society & Crime | 8 | 0.00 | 0.08 | 0.30 |
| Environment | 4 | 0.00 | 0.00 | 0.67 |

## 외부 학습 데이터 효과 (`--no-external`)

같은 fold에서 외부 영상 350개를 학습에서 뺀 결과:

| 모델 | Macro-F1 (외부 제외) | Macro-F1 (외부 포함) |
|---|---|---|
| TF-IDF word 1-2gram + LR | 0.387 | 0.399 |
| TF-IDF char 2-4gram + LR | 0.363 | 0.421 |
| EmbeddingGemma + LR | 0.636 | 0.734 |

## 해석

- 개인 데이터의 약 60%가 Entertainment라서 정확도만 보면 최빈 클래스도 0.60이 나온다. 그래서 **Macro-F1**을 주 지표로 본다.
- 임베딩 모델은 모든 fold(15/15)에서 가장 좋은 TF-IDF 모델보다 Macro-F1이 높았다 (0.73 vs 0.42).
- 차이는 표본이 적은 카테고리에서 크다. TF-IDF는 표본 18개인 Tech & Science에서 F1 0.28에 그쳤지만 임베딩은 0.80이었다. 제목에 같은 단어가 반복되지 않아도 의미가 비슷하면 묶어 주는 효과로 보인다.
- 외부 학습 데이터는 임베딩 모델의 Macro-F1을 0.64 → 0.73으로 올렸다. 소수 카테고리를 보완하는 역할을 한다.
- 남은 약점: Society & Crime(F1 0.30)과 Health & Wellness(0.66). 개인 표본이 8~16개뿐이라 추가 레이블이 가장 효과적일 것으로 보인다.
- 한계: 개인 표본이 4~8개인 카테고리의 점수는 변동이 크다. 제목만 사용했고, 평가셋은 직접 검수한 레이블이므로 레이블 기준 자체의 일관성도 영향을 준다.

## 재현

```bash
python -m openlens.compare_baseline data/training/all-reviewed-hierarchical-training.csv
```
