# NBA Word Embeddings: Custom Skip-Gram with Negative Sampling (SGNS)

This repository contains an end-to-end natural language processing pipeline built from scratch to scrape professional basketball news text, construct an optimized vocabulary dictionary, and train dense continuous word vectors using a custom PyTorch-based **Skip-Gram architecture with Negative Sampling (SGNS)**.

---

## Pipeline Overview

The project bypasses pre-trained embeddings to develop domain-specific vocabulary representations tailored explicitly to sports journalism trends, player names, and team franchises.

* **Data Acquisition**: Live multi-category text extraction from online NBA analysis feeds.
* **Architecture**: Self-implemented Skip-Gram Neural Network using dual mapping matrices (`target_embeddings` and `context_embeddings`).
* **Framework Layers**: Handcrafted tokenization loops, custom unigram smoothing probability tables, and localized metric testing interfaces.

---

## Pipeline Architecture Details

### 1. Web Scraping & Filtering Layer
* **Target Categories**: Automatically targets three distinct media clusters: `/nba-news/`, `/nba-trades/`, and `/throwbacks/`.
* **Session Optimization**: Uses `requests.Session()` to reuse underlying TCP connections alongside inline cooldown parameters (`time.sleep(3)`) to maintain stability and prevent server-side saturation.
* **Content Ingestion**: Leverages `BeautifulSoup` to scan semantic HTML headlines and isolate entry bodies while executing dual-layered sentence filters:
  * **Blacklist Elimination**: Automatically skips generic institutional strings (e.g., *"follow us on"*, *"photo credit:"*, *"privacy policy"*).
  * **Administrative Constraints**: Scrubs structural text markers like *"talkingpoints"*, *"unsubscribe"*, and *"logged"* to isolate core sporting context.

### 2. Vocabulary Construction & Text Normalization
* **Text Processing**: Standardizes text into down-cased alphabetical tokens via regular expressions, removing integers, structural formatting, and standard NLTK English stopwords.
* **Negative Sampling Smoothing Matrix**: Computes absolute frequencies across all generated tokens. To prevent highly frequent standard words from dominating negative selections, it applies the standard unigram smoothing equation:

$$P_n(w) = \frac{U(w)^{0.75}}{\sum_{w'} U(w')^{0.75}}$$

---

## Hyperparameters & Model Configuration

The deep learning model features independent target and context embedding layers optimized via the Adam algorithm:

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Embedding Dimension** | 100 | Target dimension size for dense semantic vectors |
| **Negative Samples ($k$)** | 10 | Context noise tokens drawn per positive target pair |
| **Total Training Epochs** | 40 | Deep backpropagation iteration passes over full data |
| **Learning Rate ($\eta$)** | 0.001 | Initialization boundary for the Adam optimizer |
| **Operational Batch Size** | 256 | Data mini-batch splitting size for parallel tracking |

> **Training Resiliency:** Training pairs are dynamically shuffled at the start of every epoch via `random.shuffle()` to break contiguous text sequencing patterns, preventing the network from memorizing sequence paths.

---

## Evaluation & Visual Analytics

The pipeline features a localized post-training diagnostic dashboard to evaluate vector space structural validity:

* **Cosine Semantic Similarity Interface**: Calculates vector dot-product weights normalized by their magnitude across the entire vocabulary space. This lets you inspect close semantic associations for target tokens like `'spurs'`, `'okc'`, and `'mvp'`.
* **2D t-SNE Geometric Projection**: Condenses the 100-dimensional continuous embeddings into an optimized 2D coordinate plane via an instantiated `TSNE` algorithm (configured with low perplexity and PCA initialization). Outputs structured graphical maps using a stylized layout to easily verify proximity clusters of related teams, player names, and tactical terms.

---

## Implementation Quickstart

### Model Core Architecture

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SkipGramNegSampling(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(SkipGramNegSampling, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Matrix for target word vectors
        self.target_embeddings = nn.Embedding(vocab_size, embedding_dim)
        # Matrix for context word vectors
        self.context_embeddings = nn.Embedding(vocab_size, embedding_dim)

        # Initialize tracking weights
        initrange = 0.5 / embedding_dim
        self.target_embeddings.weight.data.uniform_(-initrange, initrange)
        self.context_embeddings.weight.data.uniform_(0, 0)

    def forward(self, target_words, context_words, negative_words):
        emb_target = self.target_embeddings(target_words)
        emb_context = self.context_embeddings(context_words)
        emb_neg = self.context_embeddings(negative_words)

        # Vector dot product calculation via batched matrix multiplication (bmm)
        pos_score = torch.bmm(emb_context.unsqueeze(1), emb_target.unsqueeze(2)).squeeze()
        neg_score = torch.bmm(emb_neg, emb_target.unsqueeze(2)).squeeze()

        return pos_score, neg_score
```

Custom Loss Function Formulation
```
def sgns_loss(pos_score, neg_score):
    # Maximize target/context closeness, minimize negative noise associations
    pos_loss = F.logsigmoid(pos_score)
    neg_loss = F.logsigmoid(-neg_score).sum(dim=1)
    return - (pos_loss + neg_loss).mean()
```

Author: Samuel Antonio Cañedo Pérez

Course Affiliation: NLP Class Spring 2026
