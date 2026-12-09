# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302반 | 10팀 | 송하우 | 교재로 구현을 학습하고 AI로 개념과 오류를 확인했다. |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

- UTF-8 바이트를 BPE 토큰 ID로 바꾸고 한 칸 뒤의 타깃을 구성한다. 토큰·위치 임베딩을 합쳐 GPT 블록에 전달하고 위치별 어휘 logits로 다음 토큰을 학습한다. 생성 시 마지막 위치의 점수로 새 토큰을 선택하며, 감성 분류 시 출력층을 교체하고 리뷰별 마지막 유효 위치에서 클래스 점수를 읽는다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- 인접 토큰 ID 쌍의 빈도를 세어 최빈 쌍을 병합한다. 동률이면 두 ID를 순서대로 비교해 더 작은 쌍을 고른다. 두 토큰의 바이트를 연결하고 등록 전 어휘 크기를 새 ID로 사용한다. 기존 토큰을 유지하며 학습한 병합 순서를 인코딩에 재사용한다. Smoke에서 어휘 300개, 병합 40개와 한글 원문 복원을 확인했다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- stride 간격으로 윈도를 옮기고 타깃은 입력보다 한 칸 뒤에서 시작한다. 두 윈도가 모두 max_length를 채우는 시작점만 사용한다. 토큰 ID와 시퀀스 내 위치를 각각 임베딩 테이블의 행 번호로 사용한다.

### 2.3 Attention (single-head, causal multi-head)

- Q와 K의 내적을 sqrt(head_dim)으로 나눠 softmax 쏠림을 완화한다. 미래 위치만 가리고 Value를 가중합한다. 투영 결과를 (B, T, H, D)에서 (B, H, T, D)로 옮겨 헤드별로 계산하고, 토큰 중심으로 축을 복원한 뒤 contiguous()와 view로 헤드 특징을 결합한다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- LayerNorm은 토큰마다 특징 축을 정규화한다. FFN은 C -> 4C -> C로 변환해 숏컷에서 같은 인덱스의 특징끼리 더할 수 있게 한다. 문맥 벡터 (B, T, C)를 어휘 logits (B, T, V)로 바꾸고 학습 시 logits (B*T, V)와 타깃 (B*T,)을 교차 엔트로피에 전달한다. 생성 시에는 마지막 위치의 logits에서 다음 토큰을 고른다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- 기존 out_head의 in_features를 사용해 입력 크기를 유지하고 출력 크기를 2로 바꾼다. 앞쪽 층은 동결하고 마지막 TransformerBlock, final_norm, 분류 헤드를 갱신한다. 리뷰마다 오른쪽 패딩을 제외한 마지막 위치를 찾아 (B, T, 2)에서 (B, 2)를 선택한다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): UTF-8 모드에서 84개 통과(27.14초).
- 초기 loss와 `ln(vocab_size)` 비교: 5.861 vs ln(300) = 5.704.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): 헤드 0의 첫 행은 적용 전 [0.195, 0.249, 0.189, 0.214, 0.155], 적용 후 [1, 0, 0, 0, 0]이었다. 미래 토큰 변경 후 과거 출력은 단일 헤드 0~2 위치와 멀티 헤드 0~4 위치에서 동일했다.
- tiny-batch overfit: 초기 loss 5.7183 -> 최종 loss 0.0030 (200 step).

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 사전 학습 1 epoch, greedy 생성, 감성 분류 | 5.750 -> 4.556 | 5.802 -> 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 사전 학습 5 epoch, 생성 방식 비교, 감성 분류 | 7.058 -> 5.440 | 7.064 -> 5.633 |
| Basic | 3000 | 128 | 미측정 | 0 | 로컬 CPU 노트북에서 RUN_BASIC=False. 학습 시작 전 단계 | 미측정 | 미측정 |

- 실행 환경 (로컬 CPU / Colab GPU 등): Windows 로컬 CPU, Python 3.12.16, PyTorch 2.15.0+cpu. 표의 step은 전체 갱신 횟수이며, 손실은 첫 평가와 마지막 기록의 값이다(Smoke step 0·60, Light step 0·700).
- loss curve: (이미지 첨부)
  - Smoke: ![Smoke 손실 곡선](data/loss_smoke.png)
  - Light: ![Light 손실 곡선](data/loss_light.png)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Light, 프롬프트 `이 영화는`, greedy(temperature=0.0), 최대 40개 새 토큰.
  > 이 영화는건가 있는 이영화가 있는건....  
  > 한 �이다.�도 아깝다면 ㅋㅋ  
  > 정말이다.  
  > 이거지... 90년대에 이

  한글 표현을 일부 생성했으며 문장 중간에 UTF-8 대체 문자와 어색한 표현이 관찰됐다.
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): Smoke 체크포인트(훈련 2,000건, 검증 500건, max_length 32, 2 epoch), Light 체크포인트(훈련 4,000건, 검증 800건, max_length 64, 3 epoch).
- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - Smoke: 훈련 손실 0.684 -> 0.680, 검증 손실 0.717 -> 0.705. 마지막 epoch 관찰 정확도는 훈련 45.00%, 검증 48.44%.
  - Light: 훈련 손실 0.806 -> 0.510, 검증 손실 0.807 -> 0.690. 마지막 epoch 관찰 정확도는 훈련 73.75%, 검증 57.50%. 정확도는 로그에 표시된 평가 배치 기준이다.
  - Light 예측: `이제서야 보게된 대 명작…`은 긍정으로 맞혔으며, `개재미없다. 감독의 연출력의 한계`는 정답이 부정이지만 긍정으로 예측했다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Dataset 샘플 5개, 기대값 4개 | 마지막 윈도 | 입력과 타깃을 모두 지정 길이로 채워야 함 | 반복 시작점의 상한이 너무 큼 | 시작 범위를 `len(token_ids) - max_length`로 제한하고 테스트 통과 확인 |
| `queries @ keys.T` 배치 크기 불일치 | Q·K `(2, 3, 2)` | 키가 `(B, D, T)`여야 함 | `.T`가 배치 축까지 역순으로 변경 | `transpose(-2, -1)` 사용 후 어텐션 테스트 통과 |
| `values @ used` 배치 크기 불일치 | Value `(1, 3, 2)`, 가중치 `(1, 3, 3)` | 행렬 곱의 안쪽 축 2와 3 불일치 | 가중합의 피연산자 순서 오류 | `used @ values`로 `(1, 3, 2)`를 계산하고 어텐션 테스트 통과 확인 |
| 마스크를 끈 상태에서 처리 오류 | `causal_mask=False` | 마스크 인자에 빈 리스트 전달 | 마스크 초기값을 `[]`로 설정 | 마스크가 없으면 `None`을 전달하고 전후 가중치를 비교 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 | 슬라이딩 윈도 범위와 `in_features` | 입력과 타깃 슬라이스 작성, 기존 출력층 확인 | 원문에서 한 칸 뒤의 타깃과 Dataset 테스트 확인 |
| HINTS.md 3단계, AI | 전치 축과 Value 가중합 순서 | `keys.T`, `values @ used`를 각각 시도 | 작은 Q·K·V 예제에서 softmax 가중치를 손으로 계산해 코드와 비교 |
| 힌트 파일 | 마지막 유효 위치 계산 | 비패딩 마스크와 행별 합 출력 | 유효 길이 `[3, 2]`가 인덱스 `[2, 1]`로 바뀌는 과정 확인 |
| AI | 교재에서 본 `nn.Linear.in_features`의 의미와 배치별 인덱싱 | 교재 코드 확인 후 `len(input_batch[-1])`으로 리뷰 행 범위를 잡으려 시도 | 작은 인덱싱 예시로 선택 위치 확인. 패딩 길이를 바꿔도 분류 logits가 같은지 노트북에서 비교 |
| AI | 정답 확률과 초기 손실 | 어휘 10개에서 균등 확률 가정 | `-ln(1/10)=ln(10)`을 손으로 계산 |

---

## 7. 회고

- 이해한 개념: 사전 학습에서는 위치별 다음 토큰을 예측하고, 감성 분류에서는 리뷰마다 클래스 하나를 예측한다. 동결된 층도 순전파에서 입력에 따른 문맥 표현을 계산한다.
- 남은 질문: 학습 규모와 어휘 크기에 따른 생성 텍스트의 반복 빈도 및 UTF-8 오류 변화.
- 다시 구현할 때 확인할 것: BPE 병합 순서, 슬라이딩 윈도의 마지막 시작점, 어텐션의 마지막 두 축과 인과성, 분류의 마지막 유효 위치를 작은 예제로 먼저 검증한다.
