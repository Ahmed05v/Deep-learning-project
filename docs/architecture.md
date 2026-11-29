# Architecture and evaluation limits

```mermaid
flowchart LR
    Article --> Tokenizer --> Encoder[BART encoder]
    Encoder --> Relative[Masked relative-position signal]
    Relative --> Decoder[BART decoder]
    Targets[Shifted labels or generated prefix] --> Decoder
    Decoder --> LSTM[Residual LSTM and normalization]
    LSTM --> Logits[Vocabulary logits]
    Logits --> Loss[Token loss with padding ignored]
    Logits --> Greedy[Greedy next-token selection]
```

The added relative-position signal averages learned key-to-query offsets for valid encoder tokens, while the BART encoder retains its own positional embeddings. The same vocabulary logits serve training and experimental inference. Training predicts the current label from its predecessors. Inference encodes once, then decodes the complete prefix at each step. It supports greedy decoding and can be slower than BART's cached generation.

Inputs are capped at 512 source tokens. Long articles can lose important context. A generated summary may omit or invent facts. Training logs training loss only. A meaningful comparison would use both models on the same held-out CNN/DailyMail examples, record decoding settings and dataset versions, and compute ROUGE with an identical tokenizer and evaluation configuration.
