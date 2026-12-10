# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 10 | 송하우, 이승재, 정진영 | |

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

text를 UTF-8 기본 바이트들과 BPE를 활용해 토큰화 하고 context_length 단위로 타겟이 다음 토큰이 되도록 데이터셋을 만들었다.
데이터셋 마다 토큰 임베딩과 위치 임베딩으로 텐서를 만들고 문맥을 고려하기 위해 어텐션 레이어를 추가하고 피드 포워드 레이어를 통해 특징들의 조합을 가중치로 표현하고자 했다.
마지막 단계로 최종 정규화를 하고 출력 층을 거쳐 추론 값을 얻을 수 있다.
과정 마다 드롭아웃을 적용해 과적합을 피하도록 했고 숏컷을 통해 블록이 증가해도 앞 쪽의 gradient가 반영되면서 입력값 토큰의 의미가 유지되도록 했다.

![mini GPT 모델 구조도](data/model_architecture.svg)

구조도와 shape 표기에 쓴 기호(`src/configs.py`의 규모별 값):

| 기호 | 의미 | Smoke | Light | Basic |
|---|---|---:|---:|---:|
| B | 한 batch의 문장 수 (`batch_size`) | 4 | 8 | 16 |
| T | 한 번에 넣는 token 수 (최대 `context_length`) | 32 | 64 | 128 |
| C | 임베딩 차원 (`emb_dim`) | 64 | 128 | 192 |
| V | 어휘 크기 (`vocab_size`) | 300 | 1000 | 3000 |
| H | attention head 수 (`n_heads`) | 4 | 4 | 6 |
| `n_layers` | 트랜스포머 블록 반복 횟수 | 2 | 2 | 4 |
| `drop_rate` | 세 종류의 드롭아웃이 공유하는 비율 | 0.0 | 0.1 | 0.1 |
---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- **`get_pair_counts`**: `zip(ids, ids[1:])`로 인접 쌍을 순회하며 dict에 누적한다. `[5, 5, 5]`처럼 겹치는 구간은 `(5, 5)`가 2번으로 세어진다(빈도 계산에서는 겹침을 허용).
- **`merge_pair`**: 인덱스를 직접 움직이는 while 루프로 구현했다. 매칭되면 두 칸, 아니면 한 칸 전진하므로 `[5, 5, 5]`는 `[99, 5]`가 되고 겹쳐서 치환되지 않는다. 비교를 `tuple(ids[i:i+2]) == pair`로 해서 마지막 원소에서는 길이 1짜리 tuple이 되어 자동으로 불일치하므로, 범위 검사를 따로 두지 않았다. 입력을 수정하지 않고 새 리스트를 반환한다.
- **`train`의 병합 루프**
  - 최빈 pair는 `(빈도, -첫 ID, -둘째 ID)`를 key로 골라, 빈도가 같으면 ID가 작은 pair가 선택되게 했다. 이 규칙이 어긋나면 제공된 vocabulary와 merge 순서가 달라진다.
  - 새 ID는 등록 **직전**의 `len(self.id_to_token)`이다. 등록 후에 계산하면 1씩 밀린다.
  - `id_to_token`, `token_to_id`, `merges` 세 곳을 모두 갱신한다. `encode`는 k번째 merge의 ID를 `260 + k`로 계산하므로 `merges`의 순서가 ID 부여 순서와 같아야 한다.
  - pair가 없거나 최고 빈도가 2 미만이면 중단한다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- **시작 위치의 범위**: `range(0, len(token_ids) - max_length, stride)`. 상한을 `len - max_length + 1`로 두면 마지막 샘플의 target이 한 칸 짧아집니다.
- **target은 token 하나가 아니라 시퀀스**: `token_ids[i+1 : i+max_length+1]`. 처음에는 "입력 전체 다음의 token 하나"가 정답이라고 생각했지만, 모델이 모든 위치에서 다음 token을 예측하므로 target도 위치마다 하나씩 있어야 합니다. 입력 전체 다음의 token은 target의 마지막 칸에 들어 있습니다.
- **stride**: 샘플 간격만 정하며 마스킹과는 무관합니다. 실행에서는 `stride = max_length`(겹침 없음)를 사용했습니다. Smoke는 270개 sample, batch 4에서 67 step/epoch입니다.
- **Embedding**: token ID는 `tok_emb`의 행 번호로만 쓰이므로 ID의 크기·순서는 의미가 없습니다. `pos_emb`는 `torch.arange(T)`로 조회한 (T, C)이고 (B, T, C)에 broadcasting으로 더합니다. `pos_emb`의 행 수가 `context_length`라서 T가 이를 넘으면 안 됩니다.

### 2.3 Attention (single-head, causal multi-head)

- **축은 뒤에서부터 지정**: `queries @ keys.transpose(-2, -1)`. 같은 함수가 Day 4의 (B, T, D)와 Day 5의 (B, H, T, D)를 모두 처리합니다. 행렬 곱이 앞쪽 축을 batch로 취급하므로 head마다 반복 호출할 필요가 없습니다.
- **mask는 softmax 전에 `-inf`**: 마스킹하는 칸을 `-inf`로 채운 뒤 softmax를 적용해 weight가 정확히 0이 되고 행 합은 1로 유지됩니다. 구현은 mask를 채운 다음 `sqrt(D)`로 나누는데, `-inf`는 나눠도 `-inf`라 순서를 바꿔도 결과가 같습니다.
- **대각선은 가리지 않음**: 대각선까지 가리면 첫 행이 전부 `-inf`가 되어 softmax가 NaN이 됩니다.
- **scaling 값**: `keys.shape[-1] ** 0.5`. multi-head에서는 이 값이 `d_out`이 아니라 `head_dim`이 됩니다.
- **dropout**: value 가중합에 쓰는 weight에만 적용하고, 반환하는 `attn_weights`는 적용 전 값입니다.
  - **context vector 계산에 dropout 적용 시 이점**:
    - 정보를 여러 곳에서 모음: 한 token에 weight를 몰아주면 그 연결이 끊겼을 때 손해가 크므로, 필요한 정보를 여러 token에서 나눠서 가져옵니다.
    - 우연한 단서 암기 억제: 학습 데이터에만 있는 "이 token이 보이면 답은 이것" 같은 지름길이 수시로 끊기므로, 그것만 외우는 방식이 불리해집니다.
    - head 사이의 분담: head마다 끊기는 연결이 다르므로, 한 head가 놓친 정보를 다른 head가 보완하도록 학습됩니다.
- **head 분리**: `view(B, T, H, D)` 후 `transpose(1, 2)`로 (B, H, T, D).
- **mask 자르기**: buffer는 `context_length` 크기이므로 `self.mask.bool()[:T, :T]`로 입력 길이에 맞춥니다.
- **head 결합**: `transpose(1, 2)` 뒤에는 memory 배치가 연속적이지 않아 `contiguous()`를 거친 다음 `view(B, T, d_out)`을 합니다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- **LayerNorm**: batch가 아니라 마지막 축(`dim=-1, keepdim=True`)으로 평균·분산을 구하고, `nn.LayerNorm`과 맞추기 위해 `unbiased=False`를 사용했습니다. 분모는 `sqrt(var + eps)`(`eps = 1e-5`)입니다. `eps`는 평소 결과에는 거의 영향이 없고, 분산이 0에 가까울 때 0으로 나누는 것을 막습니다. 일반 입력에서 `nn.LayerNorm`과의 최대 차이는 2.7e-07이고, 마지막 축의 값이 모두 같은(분산 0) 입력에서도 `nn.LayerNorm`과 같이 0.0이 나옵니다.
- **FeedForward**: `Linear(C, 4C) -> GELU -> Linear(4C, C)`. token 사이 정보는 섞지 않고 각 위치를 독립적으로 변환합니다.
- **TransformerBlock (pre-LN)**: 각 경로에 들어가기 직전의 x를 shortcut으로 보관하고 `norm -> sublayer -> drop_shortcut` 결과에 더합니다. 두 번째 경로의 shortcut은 원래 입력이 아니라 첫 번째 경로의 결과입니다. 더하려면 sublayer의 출력 크기가 입력과 같아야 하므로 모든 block이 (B, T, C)를 유지합니다.
- **GPTModel.forward**: 위치 인덱스를 `torch.arange(seq_len, device=in_idx.device)`로 입력과 같은 device에 만듭니다. 출력은 softmax를 적용하지 않은 logits입니다.
- **`calc_loss_batch`**: `logits.flatten(0, 1)`로 (B*T, V), `target_batch.flatten()`으로 (B*T,)를 만들어 `cross_entropy`에 넘깁니다. 두 tensor를 같은 순서(batch 먼저, 그다음 위치)로 펼쳐야 행과 정답이 짝을 이룹니다. `cross_entropy`가 내부에서 log-softmax를 하므로 logits를 그대로 넘깁니다.
- **`generate_text_simple`**: 매 반복마다 `idx[:, -context_size:]`로 잘라 `pos_emb` 범위를 넘지 않게 하고, `logits[:, -1, :]`에서 `argmax(..., keepdim=True)`로 (B, 1)을 유지해 `dim=1`로 이어 붙입니다. 구현에는 argmax 전에 softmax가 있는데, softmax는 순서를 바꾸지 않으므로 greedy 결과에는 영향이 없습니다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- **동결 순서**: 전체 parameter를 먼저 동결한 뒤 `out_head`를 새 Linear로 교체합니다. 새로 만든 Linear는 기본값이 학습 가능이므로 따로 풀 필요가 없습니다. 반대로 교체 후 전체를 동결하면 새 head까지 얼어 버립니다. 입력 크기는 기존 `out_head.in_features`에서 가져왔습니다.
- **다시 학습시키는 범위**: 마지막 TransformerBlock과 `final_norm`, `out_head Linear`.
- **마지막 유효 위치**: `(input_batch != pad_token_id).sum(dim=1) - 1`. padding이 오른쪽에만 붙는다는 전제에서 "유효 token 수 - 1"이 마지막 위치입니다. 전부 pad인 샘플은 -1이 되므로 `clamp(min=0)`으로 위치 0을 쓰게 했습니다.
- **샘플마다 다른 위치 선택**: `logits[batch_idx, last_idx]`처럼 두 index tensor로 동시에 indexing해 (B, num_classes)를 얻습니다.
- **교재의 `[:, -1, :]`를 쓰지 않은 이유**: 데이터셋마다 맞추려는 길이(`max_length`)에 따라 패딩을 하기 때문에 같은 문장이어도 패딩의 개수가 달라질 수 있고, 같은 문장이 아니더라도 샘플 간의 문장 길이가 전부 같은 경우가 아니라면 `[:, -1, :]`는 non-pad 위치가 아닌 pad 자리를 읽게 된다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed** (2.23s), shape trace 정상, parameter 수 140,160 (Smoke)
![selfcheck 테스트 결과](data/selfcheck_output.png)
- 초기 loss와 `ln(vocab_size)` 비교: **5.764** vs **5.704** (Smoke, V=300). Light(V=1000)는 6.950 vs 6.908. 학습 전에는 모든 token에 거의 같은 확률을 주므로 loss가 `-ln(1/V)` 근처에 있어야 하고, 검증 결과로도 드러난다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - `MultiHeadAttention(d_in=8, d_out=8, num_heads=2)`, T=5 입력의 head 0 weight

    ```text
    causal_mask=True                         causal_mask=False
    [1.000 0.000 0.000 0.000 0.000]          [0.031 0.126 0.422 0.145 0.276]
    [0.447 0.553 0.000 0.000 0.000]          [0.158 0.196 0.246 0.205 0.195]
    [0.695 0.215 0.090 0.000 0.000]          [0.532 0.165 0.069 0.169 0.065]
    [0.167 0.231 0.323 0.279 0.000]          [0.142 0.196 0.274 0.236 0.153]
    [0.172 0.194 0.188 0.172 0.274]          [0.172 0.194 0.188 0.172 0.274]
    ```

    mask를 켜면 대각선 위쪽 weight의 최댓값이 0.0이고 각 행의 합은 1.0입니다. 끄면 대각선 위쪽에 최대 0.42의 weight가 생깁니다. 마지막 행은 가릴 미래가 없어 두 경우가 같습니다.
  - 미래 token 변경(T=8에서 위치 5\~7만 교체): mask를 켜면 위치 0\~4 출력의 최대 차이가 **0.00**, 바꾼 위치 5\~7은 0.198만큼 달라집니다. mask를 끄면 위치 0\~4도 0.119만큼 달라집니다.
  - `GPTModel` 전체(Smoke)에서도 위치 8\~11의 token을 바꿨을 때 위치 0\~7 logits의 차이가 **0.00**입니다. block과 norm을 모두 거쳐도 미래 정보가 과거로 새지 않습니다.
- tiny-batch overfit: 초기 loss **5.850** -> 최종 loss **0.0030** (**200** step, batch (2, 8), lr 3e-3). 50 step에서 이미 0.013입니다. 초기 대비 0.05%로, forward부터 optimizer까지 계산 graph가 연결되어 있음을 알 수 있다.
![tiny batch overfit 결과](data/tiny_batch_overfit.png)
- temperature & top-K sampling: greedy, temperature 0.8, temperature 0.8 + top-20 출력 결과
![temperature 적용 결과](data/basic_model_temperature_top_k_output.png)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 335 | 5 epoch 완료 | 5.750 -> 3.005 | 5.802 -> 3.486 |
| Light | 1000 | 64 | 660,224 | 1,600 | 10 epoch 완료 | 7.094 -> 4.492 | 7.063 -> 5.004 |
| Basic | 3000 | 128 | 2,954,112 | 1,960 | 5 epoch 완료 | 8.161 -> 5.467 | 8.162 -> 5.685 |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 Mac(Apple Silicon), device `mps`, Python 3.12.16, torch 2.15.0, conda 환경 `gpt-lab`
- loss curve: (이미지 첨부)

  ![Smoke loss](data/loss_compare_smoke.png)
  ![Light loss](data/loss_compare_light.png)
  ![Basic Loss](data/loss_compare_basic.png)

- `data/*.png`는 `.gitignore` 대상이라 저장소에 올라가지 않습니다. 제출할 때 이미지를 따로 첨부해야 합니다.

  | | Smoke | Light | Basic |
  |---|---:|---:|---:|
  | 검증 텍스트 글자 수 | 1,000 | 10,000 | 121,314 |
  | encode한 token 수 | 1,762 | 8,230 | 71,350 |
  | 글자당 token 수 | 1.762 | 0.823 | 0.588 |
  | token당 val loss | 3.486 | 5.004 | 5.685 |
  | **글자당 val loss** | **6.14** | **4.12** | **3.34** |
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Basic, 저장된 `data/basic_ckpt.pth`, prompt `이 영화는`, 40 token 생성

  | 생성 방식 | 결과 (줄바꿈은 `/`로 표시) |
  |---|---|
  | greedy (temperature 0) | 이 영화는 정말 잘만들었으면 하지못할듯.. / 너무너무너무너무너무너무너무좋고...이렇게 잘만들었으면..이렇게 잘만들었으면..진짜 재밌음... / 정말 |
  | temperature 0.8, top-k 20 (seed 0) | 이 영화는 정말 재미있었다면,연출, 그닥... / 평점에 보겠다..17년만에 다시보고싶음 / 시간이 아닌영화도 좋고 10년이 지난다큐를 못한 사랑과 이 |

  어절 단위로는 대부분 온전한 한국어이고 리뷰 말투("진짜 재밌음", "다시보고싶음")와 줄바꿈 단위의 리뷰 구분이 나타나지만, 문장 전체의 뜻은 통하지 않습니다. greedy는 같은 구절("너무", "이렇게 잘만들었으면")을 반복하고, sampling에서는 반복이 줄어듭니다. 학습 중 greedy 출력은 epoch 1의 "가고가고.가고한이나이…"에서 epoch 3 이후 "정말 재미있어요" 같은 구절로 바뀌었습니다.

  같은 prompt와 같은 길이의 greedy 결과를 작은 규모와 비교하면 다음과 같습니다(각각 저장된 checkpoint 사용).

  | 규모 | greedy 결과 (줄바꿈은 `/`로 표시) |
  |---|---|
  | Smoke | 이 영화는 영화 / 어네 맄 턤이� 영화 / 스스� 연 연 연 � |
  | Light | 이 영화는지루이다. 이영화는건가 있었다운영화 / 진짜 ㅋㅋ / 정말 어떻게 봤어요. ㅇㅇ고 ㅇㅇㅇ |

  Smoke는 온전한 글자가 나오지만 "영화" 외에는 단어를 이루지 못하고 깨진 문자(`�`)가 남아 있습니다. Light는 리뷰 말투의 조각("진짜 ㅋㅋ", "봤어요.")이 나오고, Basic에서 어절의 형태가 가장 온전합니다.
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): 저장된 checkpoint를 backbone으로 노트북 Day 8 셀의 조건(seed 42, AdamW lr 5e-4, weight decay 0.1, batch 16)으로 실행했습니다. Light와 Basic은 데이터 수와 epoch를 같게 두었습니다.

  | backbone | train / val 데이터 수 | max_length | epoch | 학습 / 전체 parameter |
  |---|---|---:|---:|---|
  | Smoke (`smoke_ckpt.pth`) | 2,000 / 500 | 32 | 2 | 50,050 / 121,090 |
  | Light (`light_ckpt.pth`) | 4,000 / 800 | 64 | 3 | 198,402 / 532,482 |
  | Basic (`basic_ckpt.pth`) | 4,000 / 800 | 128 | 3 | 445,058 / 2,378,498 |

- 감성 분류 loss, 관찰 정확도, 예측 예시:

  | backbone | train loss | val loss | train 정확도 (epoch별) | val 정확도 (epoch별) |
  |---|---|---|---|---|
  | Smoke | 0.837 -> 0.628 | 0.816 -> 0.716 | 48.75% -> 62.50% | 47.50% -> 50.62% |
  | Light | 0.930 -> 0.557 | 0.848 -> 0.667 | 60.00% -> 71.25% -> 77.50% | 58.13% -> 55.00% -> 63.44% |
  | Basic | 0.890 -> 0.343 | 0.769 -> 0.652 | 62.50% -> 73.75% -> 85.00% | 64.06% -> 63.12% -> 67.19% |

  정확도는 `eval_iter=5`개 batch만으로 계산한 값입니다(train 80개, val 320개). 표본이 작아 몇 %p의 변동은 의미를 두기 어렵습니다. Smoke는 train loss가 0.628까지 내려갔지만 val loss는 0.716으로 ln 2 = 0.693보다 높고 val 정확도도 50.62%여서 찍기와 구분되지 않습니다. Light는 val loss가 0.667, Basic은 0.652까지 내려가 약하게나마 학습되었습니다. val 정확도는 Basic이 67.19%로 가장 높지만, Light와의 차이 3.75%p는 320개 표본에서 우연으로도 생길 수 있는 크기(정확도 하나의 표준 오차가 약 2.7%p)여서 Basic backbone이 더 낫다고 단정하기 어렵습니다. 세 backbone 모두 train 정확도만 계속 오르고, Basic은 train 85.00%와 val 67.19%의 차이가 가장 커서 과적합이 가장 뚜렷합니다.

  Light와 Basic 분류 모델의 예측 예시(validation 앞 5개, Light 3개·Basic 4개 정답):

  | 정답 | Light 예측 | Basic 예측 | 리뷰 |
  |---|---|---|---|
  | 부정 | 긍정 | 부정 | 개재미없다. 감독의 연출력의 한계 |
  | 긍정 | 긍정 | 부정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
  | 부정 | 부정 | 부정 | 소주미라클을 만들어라 |
  | 긍정 | 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
  | 부정 | 긍정 | 부정 | 블랙 코미디가 싫어요. |

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| 오류 메시지 없이 `LayerNorm` 출력이 전부 `nan` | `LayerNorm(8)(torch.full((1, 1, 8), 3.0))` (마지막 축의 값이 모두 같은 입력) | 출력 (1, 1, 8)이 전부 `nan`. 같은 입력에서 `nn.LayerNorm`은 전부 0.0. "분산이 0이어도 출력이 유한하다"는 조건이 깨짐 | `forward`에서 `torch.sqrt(var)`로 나눴음. docstring의 `sqrt(var + eps)`에서 `eps`가 빠져 0/0이 됨. 테스트는 분산이 0인 입력을 넣지 않아 통과했음 | 분모를 `torch.sqrt(var + self.eps)`로 바꾼 뒤 같은 입력의 출력이 전부 0.0으로 `nn.LayerNorm`과 일치. 일반 입력에서 `nn.LayerNorm`과의 최대 차이는 2.0e-06에서 2.7e-07로 줄어듦. 전체 테스트 84개 통과, Smoke·Light 재학습의 loss 기록은 바꾸기 전과 동일(4장) |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| AI (Claude) | `LayerNorm.forward`의 분모에 `eps`가 빠져 분산 0인 입력에서 `nan`이 된다는 지적(보고서 초안 작성 중 AI가 코드를 읽다가 발견)과 `eps`의 의미. 코드 수정은 AI가 하지 않음 | - | 수정 후 분산 0 입력에서 0.0, `nn.LayerNorm`과의 차이 2.7e-07, 전체 테스트 84개 통과(5장) |
| AI (Claude) | 이 보고서의 초안 작성. `selfcheck`와 노트북 검증 셀(같은 seed·설정)을 실행해 3·4장의 수치를 채움. 1장의 기호표도 AI가 `src/model.py`, `src/configs.py`를 읽고 작성 | LLM 모델 구조도 제시 및 설명 작성 | 재실행한 모델의 loss 기록이 저장된 checkpoint의 학습과 같음을 확인(4장). 구조도는 `GPTModel.forward`, `TransformerBlock.forward`의 호출 순서와 대조. 본문 내용은 팀원이 코드와 대조해 검토 필요 |

---

## 7. 회고

- 이해한 개념:
  - GPTModel 기본 구조
  - 어텐션과 트랜스포머 개념
- 남은 질문:
  - 분류의 validation 정확도는 Smoke 50.62%, Light 63.44%, Basic 67.19%로 backbone 규모가 클수록 높았습니다. 다만 Smoke는 데이터 수, epoch, max_length가 나머지와 달라서 차이가 backbone 때문인지 분류 학습 조건 때문인지 구분하지 못했습니다. 데이터 수와 epoch를 맞춘 Light와 Basic의 차이 3.75%p도 320개 표본으로는 우연과 구분되지 않습니다. validation 전체로 평가하고 seed를 바꿔 반복해야 backbone 규모의 효과를 말할 수 있는데, 거기까지 확인하지 못했습니다.
  - Basic backbone 분류는 train 정확도 85.00%, val 정확도 67.19%로 간격이 가장 컸습니다. 다시 학습시키는 parameter가 445,058개로 가장 많은데 분류 데이터는 4,000개로 같아서 과적합이 커진 것으로 보이지만, 데이터를 늘리면 간격이 줄어드는지는 확인하지 못했습니다.
  - Basic은 Light보다 train/val loss 간격이 작았습니다(0.22 대 0.51). 그런데 데이터 양(약 14배)과 함께 vocabulary, context 길이, 모델 크기, 검증 데이터의 범위도 달라져서, 어느 요인의 효과인지 분리하지 못했습니다. 한 가지 요인만 바꾼 비교가 필요합니다.
- 다시 구현할 때 확인할 것:
  - 규모가 큰 실행 전에 tokenizer의 encode 결과를 저장해 재사용하는지. Basic에서는 BPE 학습에 1,128초, encode에 393초가 걸렸습니다. vocabulary와 encode 결과를 파일로 저장해 두면 `num_epochs`만 바꿔 다시 실행할 때 이 시간을 반복하지 않습니다.