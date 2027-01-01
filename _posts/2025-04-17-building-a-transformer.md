---
layout: post
title: "Building a Transformer in PyTorch, layer by layer"
date: 2025-03-07 15:00:00
last_updated: 2026-10-31
description: "Positional encoding, self-attention, multi-head attention and cross-attention, then the encoder and decoder layers, written in PyTorch one module at a time."
tags: [machine-learning, transformers, multihead-attention, positional-encoding, nlp]
categories: machine-learning
featured: false
og_image: https://modelsofmind.com/assets/posts/tfs/02/cover.png
---

[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=plastic&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/qmarva/implementing-transformer-en) [![Colab](https://img.shields.io/badge/Colab-F9AB00?style=plastic&logo=google-colab&logoColor=white)](https://colab.research.google.com/drive/1m34XYFZZTt-jbHo2OXlUfxR33zvFbXJZ?usp=sharing)

*This post is from the first version of my Transformer course. The current course builds the Transformer again, line by line, and checks it against real models: [A Transformer from scratch in PyTorch](/blog/2026/transformers-from-scratch-02-transformer/).*

## A model that reads everything at once
{: id="building-a-transformer"}

Earlier neural networks, RNNs and LSTMs, read a sequence one element at a time, from beginning to end. The Transformer, described in the 2017 paper *Attention Is All You Need*, processes the whole sequence at once, in parallel, and so it trains much faster.

What makes this possible is *self-attention*: for every word the model can take any other word into account, wherever it stands. BERT and GPT are built on this architecture. Here we will put it together layer by layer.

First, install and import the libraries. You can run these two cells without reading them; the model itself needs only `torch` and `math`.

```python
%%capture
!pip install -q torchdata==0.3.0 torchtext==0.12 spacy==3.2 altair==5.5.0 GPUtil==1.4.0
!python -m spacy download de_core_news_sm
!python -m spacy download en_core_web_sm
```

```python
import os
import time
import math
import copy
import spacy
import GPUtil
import pandas as pd
from typing import *
from itertools import chain

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

import altair as alt
from altair import Chart

alt.data_transformers.disable_max_rows()
```

## How the model knows the order of words
{: id="positional-encoding"}

A Transformer works with numbers. So the text is first cut into tokens (the [post on tokenization](/blog/2025/tokenization/) shows how), and each token becomes a vector. This vector is called an *embedding*, and it holds the meaning of a word or a part of a word.

RNNs and LSTMs knew the order of words without any help, since they went through them one after another. A Transformer reads everything at once, and without information about position it could not tell "dog bites man" from "man bites dog". In Russian the case endings would often give the answer away; in English only the order does.

This is what *positional encoding* is for. To each token's embedding we add another vector of the same length, which depends only on the place in the sequence. Now "cat" at position 1 differs from "cat" at position 5. The vector is computed with sines and cosines of different frequencies:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

where $$pos$$ is the position, $$d_{\text{model}}$$ is the length of the embedding, and $$i$$ is the index of the pair of vector components, since they go in pairs.

### What this strange formula is good for
{: id="why-does-this-strange-formula-encode-relative-positions"}

#### It shows how far apart two words are
{: id="first-the-model-can-generalize-to-sequences-longer-than-those-seen-during-training"}

The vector for position $$pos$$ is made of sines and cosines, and the vector for position $$pos + k$$ can be put together from the same values. This is the school formula for the sine of a sum:

$$\sin(pos + k) = \sin(pos)\cos(k) + \cos(pos)\sin(k)$$

A shift of $$k$$ positions is a weighted sum of the original sine and cosine, and the weights depend only on $$k$$. So "three positions later" looks the same to the model at the beginning of a text and at the end. The authors of the paper hoped that this would also let it handle sequences longer than those it was trained on.

#### Some numbers in the vector change fast and others slowly
{: id="second-the-distance-between-any-two-time-steps-is-consistent-across-the-sequence"}

Because of the term $$10000^{2i/d_{\text{model}}}$$ the frequency falls geometrically from one pair of components to the next. At the beginning of the vector, where $$i$$ is small, the denominator is close to 1 and the oscillations are fast. They tell even neighbours apart, such as positions 101 and 102.

Further along the vector the oscillations slow down. They no longer separate neighbours, but they do separate distant places, the first hundred positions from the second, say.

#### Every position gets its own code
{: id="third-this-formula-yields-unique-encodings-for-each-position"}

One sine is not enough, because a wave passes through the same values on the way up and on the way down. The cosine of the same frequency differs at those two points, so together they fix the place on the wave.

After a full turn the pair repeats, and here the other frequencies help: while the fast pairs start over, the slow ones have moved on, and no two positions end up with the same vector.

---

The addition itself needs no trainable parameters. In a vector this long there is room for both meaning and position, and the model learns to use them separately.

The encodings can also be learned during training, like the embeddings. The authors tried both and got nearly identical results.

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)].detach()
        return self.dropout(x)
```

The `Dropout` layer, here and below, zeroes a random part of the numbers during training so that the model doesn't learn the examples by heart.

## Attention
{: id="attention-self-attention-multi-head-attention"}

### Queries, keys and values around a table
{: id="attention"}

Imagine you are at a table with 50 experts, and everyone has a question for the others. Yours is this:

> "I need an opinion on Japanese cars."

This is your *query*, $$Q$$. In front of each expert stands a card with a short description, and this is the expert's *key*, $$K$$. One says "I'm a mechanic specializing in Japanese cars", another "I'm a chef who knows Italian cuisine", a third "I'm a driver who owned a Subaru". What an expert will say when asked is the *value*, $$V$$.

You compare your query with the keys of the others. The better a key matches, the more attention you pay. The mechanic will probably get the largest weight and the driver a smaller one, while the chef can keep quiet for now. You add up everything you hear with these weights, and that is your answer.

*Attention* works the same way. It is a function that takes a query and a set of key-value pairs and returns a weighted sum of the values. The queries and keys only decide whom to listen to, and what is heard comes from the values, which is why there are three matrices and two would not do.

The model learns to write the queries and the cards by itself. In the course of training the chef may well rewrite the card: it turns out that what they really know is Italian sewing machines.

---

### Self-attention step by step
{: id="self-attention"}

Attention is called *self-attention* when the queries, keys and values all come from the same sequence. The original Transformer uses *scaled dot-product attention*. The name is long, and the steps are few.

For each input vector $$x$$, a word's embedding for example, we compute a query, a key and a value:

$$Q = xW_q,\quad K = xW_k,\quad V = xW_v$$

Here $$W_q$$, $$W_k$$ and $$W_v$$ are trainable weight matrices. $$Q$$ and $$K$$ must have the same length, which is called $$d_k$$.

The query $$Q_i$$ of position $$i$$ is multiplied by every key $$K_j$$ with the dot product. The larger the result, the better the key matches:

$$\text{score}(i, j) = Q_i \cdot K_j^T$$

The longer the vectors, the larger the dot products, and with large scores the softmax in the next step would give almost all the weight to one word. The gradients would then become tiny and learning would stall. So the scores are divided by $$\sqrt{d_k}$$:

$$\text{scaled\_score}(i, j) = \frac{Q_i \cdot K_j^T}{\sqrt{d_k}}$$

Softmax turns each row of scores into shares that add up to one. These are the attention weights:

$$\alpha_{ij} = \text{softmax}\left( \frac{Q_i \cdot K_j^T}{\sqrt{d_k}} \right)$$

What is left is to add up the values $$V_j$$ with these weights:

$$\text{Attention}(Q_i, K, V) = \sum_j \alpha_{ij} V_j$$

The result is a new vector for position $$i$$, with the context taken into account. For the whole sequence, all the steps fit into one formula:

$$\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{QK^T}{\sqrt{d_k}} \right)V$$

These are matrix operations, so all the positions are computed in parallel.

---

### Why attention has several heads
{: id="multi-head-attention"}

One may need to know different things about the same word: which verb it agrees with, what the pronoun next to it refers to. So attention is computed in several copies, called *heads*, and each can learn to look for something of its own. Together they are called *multi-head attention*.

Let the input be a matrix of embeddings $$X \in \mathbb{R}^{n \times d_{\text{model}}}$$, where $$n$$ is the length of the sequence and $$d_{\text{model}}$$ is the length of an embedding. For each head $$h \in \{1, \dots, H\}$$ the input $$X$$ becomes queries, keys and values as before, only now each head has its own trainable matrices:

$$Q_h = X W_h^Q,\quad K_h = X W_h^K,\quad V_h = X W_h^V$$

Usually $$d_k = d_v = \frac{d_{\text{model}}}{H}$$, so that all the heads joined together give back the original length $$d_{\text{model}}$$. Each head computes the attention we have just taken apart:

$$\text{Attention}_h(Q_h, K_h, V_h) = \text{softmax}\left( \frac{Q_h K_h^T}{\sqrt{d_k}} \right) V_h$$

The outputs of all $$H$$ heads are joined along the last dimension:

$$\text{Concat}( \text{head}_1, \dots, \text{head}_H ) \in \mathbb{R}^{n \times (H \cdot d_v)}$$

A final linear layer mixes what the different heads have found and returns a vector of length $$d_{\text{model}}$$:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W^O$$

where $$W^O \in \mathbb{R}^{(H \cdot d_v) \times d_{\text{model}}}$$ is the trainable weight matrix of that layer.

In the code the matrices of all the heads are stored as one large matrix each, `W_q`, `W_k` and `W_v`, and `view` divides the result into heads:

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # Q: [batch_size, num_heads, seq_len, head_dim]
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        attn_probs = F.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, V)
        return output
        
    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        output = self.W_o(attn_output)
        return output
```

## The feed-forward network
{: id="feedforward"}

Attention gathers information for each token from the others. The *feed-forward network* (FFN) then processes it for each token separately. It comes after attention in every layer of the encoder and the decoder.

It is a small network: two linear transformations with a non-linear activation function between them, usually *ReLU*, which replaces negative numbers with zero. The same network is applied to every token.

Its inner layer is usually wider than the model. In *Attention Is All You Need* the inner width, $$d_{\text{ff}}$$, is four times $$d_{\text{model}}$$, 2048 against 512 for the base model. Other ratios, such as doubling, are possible too.

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = self.dropout(F.relu(self.linear1(x)))
        x = self.linear2(x)
        return x
```

## The encoder
{: id="encoderlayer"}

The original Transformer translated from one language to another and had two halves. The *encoder* reads the input sequence and builds a vector for each token with the context taken into account. The *decoder* uses these vectors to write the translation.

The encoder is a stack of identical layers, 6 of them in the original paper. Each layer has two parts that we already know, multi-head self-attention and the feed-forward network.

Each part has a *residual connection*: its input is added to its output. This makes it easier for gradients to pass through a deep model during training and keeps what was in the original sequence. After the addition comes *layer normalization*, which keeps the numbers within a reasonable range.

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x, mask=None):
        # Self attention
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed forward
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x
```

## The decoder
{: id="decoderlayer"}

The decoder is also a stack of identical layers, usually as many as in the encoder. To self-attention and the feed-forward network each of them adds a third part, *encoder-decoder attention*, also called cross-attention.

Its queries come from the decoder, its keys and values from the encoder. This is how the decoder looks at the right places of the source text while it chooses the next word of the translation.

Self-attention in the decoder is modified. No position may look at later ones, or during training the model would see the answer. A *mask* takes care of this: before the softmax it replaces the scores of the forbidden connections with $$-\infty$$ (in the code, with minus a billion).

During training the decoder's input is also shifted one token to the right, so the prediction for position $$i$$ depends only on the known outputs at positions less than $$i$$.

Residual connections and layer normalization surround each part, as in the encoder.

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x, enc_output, src_mask, tgt_mask):
        # Self attention (маскированное)
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Cross attention (с выходом энкодера)
        attn_output = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        
        # Feed forward
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x
```

## The whole Transformer
{: id="transformer"}

Now all of this goes into one model that can be trained on pairs of sequences, such as a text and its translation. The encoder and the decoder each have `num_layers` layers, `EncoderLayer` and `DecoderLayer`.

The last layer, `fc_out`, turns a vector of length $$d_{\text{model}}$$ into a vector as long as the vocabulary of the target language. The numbers in it are called *logits*, and they are the scores of all the tokens in the vocabulary, not yet normalized:

$$\text{output} = W_{\text{out}} \cdot \text{dec\_output} + b_{\text{out}}$$

Softmax turns these logits into a probability distribution over the vocabulary, and the next word is selected from it. You won't find it in the code. In training the loss function, for example `nn.CrossEntropyLoss`, applies it by itself; when you generate text there is no loss, so you apply it yourself.

```python
class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8, num_layers=6):
        super().__init__()
        self.encoder_embedding = nn.Embedding(src_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout=0.1)
        
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads) for _ in range(num_layers)])
        
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        src_emb = self.positional_encoding(self.encoder_embedding(src))
        enc_output = src_emb
        for layer in self.encoder_layers:
            enc_output = layer(enc_output, src_mask)
        
        tgt_emb = self.positional_encoding(self.decoder_embedding(tgt))
        dec_output = tgt_emb
        for layer in self.decoder_layers:
            dec_output = layer(dec_output, enc_output, src_mask, tgt_mask)
        
        output = self.fc_out(dec_output)
        return output
```

## Checking the shapes
{: id="testing-transformer-just-run-it"}

This test passes random numbers through each part and checks that the outputs have the right shapes. Don't expect a translation, because nobody has trained the model yet:

```python
def test_transformer():
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_heads = 8
    src_vocab_size = 100
    tgt_vocab_size = 100
    num_layers = 2

    # Generate synthetic data
    src = torch.randint(0, src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, seq_len))
    
    # Generate masks (example)
    src_mask = torch.ones(batch_size, 1, 1, seq_len)  # No masking
    tgt_mask = torch.tril(torch.ones(seq_len, seq_len)).expand(batch_size, 1, seq_len, seq_len)  # Causal mask

    # Initialize the model
    transformer = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers
    )

    print("=" * 50)
    print("1. Positional Encoding Test")
    pe = PositionalEncoding(d_model, dropout=0.1)
    x = torch.randn(1, seq_len, d_model)
    print(f"Before PE: mean={x.mean().item():.4f}, std={x.std().item():.4f}")
    x_pe = pe(x)
    print(f"After PE: mean={x_pe.mean().item():.4f}, std={x_pe.std().item():.4f}")
    print(f"PE Shape: {x_pe.shape} (should be [1, {seq_len}, {d_model}])")

    print("\n2. Multi-Head Attention Test")
    mha = MultiHeadAttention(d_model, num_heads)
    q = k = v = torch.randn(batch_size, seq_len, d_model)
    attn_output = mha(q, k, v)
    print(f"Attention output shape: {attn_output.shape} (should match {q.shape})")
    print(f"Max value: {attn_output.max().item():.4f}")
    print(f"Min value: {attn_output.min().item():.4f}")

    print("\n3. Encoder Layer Test")
    encoder_layer = EncoderLayer(d_model, num_heads)
    enc_input = torch.randn(batch_size, seq_len, d_model)
    enc_output = encoder_layer(enc_input)
    print(f"Encoder output shape: {enc_output.shape} (should match {enc_input.shape})")
    print(f"Data changed: {torch.allclose(enc_input, enc_output, atol=1e-4)} (should be False)")

    print("\n4. Decoder Layer Test")
    decoder_layer = DecoderLayer(d_model, num_heads)
    dec_input = torch.randn(batch_size, seq_len, d_model)
    dec_output = decoder_layer(dec_input, enc_output, src_mask, tgt_mask)
    print(f"Decoder output shape: {dec_output.shape} (should match {dec_input.shape})")
    print(f"Output norm: {dec_output.norm().item():.4f}")

    print("\n5. Full Transformer Test")
    print("Input data:")
    print(f"src: {src.shape} (max={src.max().item()}, min={src.min().item()})")
    print(f"tgt: {tgt.shape} (max={tgt.max().item()}, min={tgt.min().item()})")

    output = transformer(src, tgt, src_mask, tgt_mask)
    print("\nOutput shape check:")
    print(f"Expected shape: ({batch_size}, {seq_len}, {tgt_vocab_size})")
    print(f"Actual shape:   {output.shape}")

    print("\nGradient check:")
    dummy_loss = output.sum()
    dummy_loss.backward()
    has_gradients = any(p.grad is not None for p in transformer.parameters())
    print(f"Gradients computed: {has_gradients} (should be True)")

    print("\n6. Model Parameters Check:")
    total_params = sum(p.numel() for p in transformer.parameters())
    print(f"Total parameters: {total_params}")
    print(f"Encoder embedding params: {sum(p.numel() for p in transformer.encoder_embedding.parameters())}")
    print(f"Decoder embedding params: {sum(p.numel() for p in transformer.decoder_embedding.parameters())}")

    print("\nTest completed!")
```
