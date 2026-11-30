# Visual Question Answering for Remote Sensing Images

Group 20 · Q20 · Individual project

## Introduction

The task is to answer questions about a satellite image using both the image and the question.

## Dataset

RSVQA-LR uses Sentinel-2 RGB tiles and questions derived from OpenStreetMap. It covers presence, counting, comparison and rural/urban questions. We use the official splits and the paper's five count ranges.

```text
Split  Images  Questions
train     572      57223
  val     100      10005
 test     100      10004
```

## Model and training

A frozen, ImageNet-pretrained ResNet-18 converts an image into 512 features. A 128-unit LSTM encodes the question. A two-layer classifier combines both vectors and predicts one of 9 answers. We trained with AdamW, a learning rate of 0.001, batches of 256 and a seed of 20 for 12 epochs. Epoch 11 achieved the highest validation accuracy (86.94%).

## Results

```text
Question type  Questions  Correct  Accuracy (%)
      Overall      10004     8421         84.18
         comp       4002     3604         90.05
        count       2947     2057         69.80
     presence       2955     2673         90.46
  rural_urban        100       87         87.00
```

## Example predictions

![Test predictions](examples.png)

## Error analysis

The lowest-scoring type was count (69.80%). Its most common true-to-predicted errors were 0 → 1–10 (185 cases), 11–100 → 1–10 (158 cases), 1–10 → 11–100 (139 cases).

Small objects can blend into the background at 10 m resolution. The pooled ResNet features also lose information about where objects are, which can make counting and comparisons difficult. Differences between satellite capture dates and map annotations could also contribute to some mismatches.

## Conclusion and future work

The CNN–LSTM baseline achieved 84.18% overall test accuracy. Future work could compare the LSTM with a small BERT-style encoder or retain spatial image features to investigate counting errors.

[Official dataset](https://doi.org/10.5281/zenodo.6344334) · [Lobry et al. (2020)](https://arxiv.org/abs/2003.07333)
