# LanguageModel

This is an experimental personal research project about language models.

## Introduction

The current large language model(LLM) architetures based on machine learning and transformers have displayed great achievements. But a more detailed inspection of the transformer architecure has roused some criticisms of mine, and according to my intuitions, the design could be improved to make the model more efficient and more explanable.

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

During inference, the context window (also KV-cache) stores all previously generated tokens and all of them participate in calculating the attention scores, even though the early output tokens are actually no longer relevant to generating the next output tokens. In the natural number example, the already generated numbers no longer needs to be stored, and in the tree example, the already generated subtree could also be eliminated. This is rather straightforward under current computer architecure and program optimizations, that only the context that is needed for generating the remaining outputs is kept. The human brain also does't store everything in the context explicitly but rather stores concepts already abstracted from the context.

There are existing researches on KV cache eviction as an optimization { KV-CAT (2026), Dynamic Memory Compression (2024), Transformers are Multi-State RNNs (2024) }, but they don't directly address the problem with the principle, that the context should rather be bounded, dynamic and abstract.

Moreover, in LLMs and neural networks in general, each prediction involves calculation using all of it's learned parameters that encodes the entire knowledge base of the model, most part of it being completely irrevelant to the current prediction task. This is against the principle of space and time locality in the computer architecture.

It is still important that we now have both the success of traditional computer architectures for definite tasks and the success of AI architectures for flexible tasks on the two ends, that could provide solid reference points and limits for the future evolution of language models. And I would predict that LLMs in the future should evolve towards those basic principles that computer architectures have long been working on, being able to work as well without an enormous computation overhead.
