# On Language Models

This is an experimental personal research project about language models.

## Introduction

The current large language model (LLM) architetures based on machine learning and transformers have displayed great achievements. But a more detailed inspection of the transformer architecure has roused some critiques of mine, and according to my intuitions, the design could be improved to make the model more efficient and more explainable.

*Example*

Consider the generation task of a tree:

```
0
- 1
  - 1.1
  - 1.2
- 2
  - 2.1
  - 2.2
  ...
```

And even simpler, the generation of natural numbers until a certain limit:

```
0
1
2
...
n
```

During inference, the context window (also KV-cache) stores all previously generated tokens and all of them participate in calculating the attention scores, even though the early output tokens are actually no longer relevant to generating the next output tokens. In the natural number example, the already generated numbers no longer needs to be stored, and in the tree example, the already generated subtree could also be eliminated. This is rather straightforward under current computer architecure and program optimizations, that **only the context that is needed for generating the future outputs should be kept**. The human brain also does't store everything in the context explicitly but rather stores concepts already abstracted from the context, and the transforms of concepts don't necessarily involve expressed natural languages.

There are existing researches on KV cache eviction as an optimization, like { KV-CAT (2026), Dynamic Memory Compression (2024), Transformers are Multi-State RNNs (2024) }, but they don't directly address the problem with the principle, that the context should rather be **bounded, dynamic and abstract**.

Moreover, in LLMs and neural networks in general, each prediction involves calculation using all of it's learned parameters that encodes the entire knowledge base of the model, most part of it being completely irrevelant to the current prediction task. This is against the principle of **space and time locality** in the computer architecture, that only the active program and data of the current task are loaded at the nearest reachable place, while the other irrelevant data remain inactive and distant.

There are also researches like { Mixture of Experts (MoE) } that selectively activates a sub-network on certain tasks, and { Retrieval-Augmented Generation } that trains the network to index external sources, but they did't question about the storage behaviour of the neural network itself.

It is still important that we now have both the success of traditional computer architectures for definite tasks and the success of AI architectures for flexible tasks on the two ends, that could provide solid reference points and limits for the future evolution of language models. And I would predict that LLMs in the future should evolve towards those basic principles that computer architectures have long been working on, being able to work as well without an enormous computation overhead.

## Related Topics and Results

### State Space Models (SSMs)

### Recurrent Neural Networks (RNNs)

### Transformer and Attention

### KV-Cache Eviction

### Dynamic Memory Compression

### Recurrent Transformers

### Mixture of Experts

### Retrieval-Augmented Generation

### Neural Network Memorization

### Spacial Indexes

### Indexing in High-dimensional Space
