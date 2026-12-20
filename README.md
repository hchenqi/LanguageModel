# On Language Models

This is an experimental personal research project about language models.

## Introduction

The current large language model (LLM) architetures based on deep learning and transformers have displayed great achievements. But a more detailed inspection of the transformer architecure has roused some critiques of mine, and according to my intuitions, it could be improved to become more efficient and more explainable.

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

There are also researches like { Mixture of Experts (MoE) } that selectively activates a sub-network on certain tasks, and { Retrieval-Augmented Generation } that trains the network to index external sources, but they did't question much about the storage behaviour of the neural network itself.

It is still important that we now have both the success of traditional computer architectures for definite tasks and the success of AI architectures for flexible and ambiguous tasks on the two ends, that could provide concrete reference points and limits for the future evolution of language models. And I would predict that LLMs in the future should evolve towards those basic principles that computer architectures have long been designed with and be able to work as well without an enormous computation overhead.

I would attempt to design the language model this way, a bit different from the LLMs, which has an explicit memory storing the mappings between concepts that can be shaped during learning or inference, a bounded and dynamic context storing the active concepts, and a transformer that selects related concepts and forms new concepts, possibly reading from or writing to the memory. The most difficult problem now seems to be the trainable mapping as the memory without neural networks, and also the representation of concepts and natural transforms of concepts.

## Related Topics and Results

### Word/Sentence Embedding




### State Space Models (SSMs)

Mamba
RetNet
Titans
MemGPT

### Recurrent Neural Networks (RNNs)

properties:
- maintains a fixed-size state as the output from the last block and the input to the next block, all blocks sharing the same parameters
- during backpropagation through time (BPTT), the gradients from all occurrences of the block are simply summed for one update step

cons:
- history information lost over long sequences
- vanishing or exploding gradient during training due to iterations multiplying with the same weights

critiques:
- different state values could index to different weights to multiply with, therefore avoiding exponential growth multiplying with the same weight, because the function could be more flexible like a mapping with spacial indexes than just matrix multiplication

related:
- Hypernetworks (generate weights dynamically)
- Dynamic RNNs (change computation based on the current state)
- GRU (adapt information flow through gates)
- Orthogonal RNNs (norm-preserving recurrent transformations)
- Differentiable lookup
- Vector quantization and discrete latent-state models

### LSTM



### Transformers

properties:
- input as a list of token embeddings of arbitrary length
- each vector element of the list processed parallel sharing the same network parameters
- the size of the list remains the same in deeper layers
- only the last token preserved in the last layer for next token prediction
- attention integrates information from previous tokens into the current token
- generated token appended to the input list for the next round

pros:
- access to arbitrary historical tokens
- enables parallelizable training

cons:
- increasing context size during inference

### KV-Cache Eviction

### Dynamic Memory Compression

### Recurrent Transformers

### Mixture of Experts

### Retrieval-Augmented Generation


### Neural Network Memorization

train a neural network for a list of mapping of fixed but randomly generated integers, then increase the list
(the complexity of the network proportional to the length of the list?)

### Neural Turing Machines

### Differentiable Neural Computers

### Vector Quantized Variational Autoencoders (VQ-VAE)

objective:
- reconstruction loss: decoder reconstruction of the original input from quantized representations
- codebook loss: codebook vectors moving toward the encoder outputs assigned to them
- commitment loss: encoder outputs staying close to their assigned codebook vectors

properties:
- searches the nearest-neighbor of a continuous vector in a codebook of vectors and represent the vector with the codebook index
- codebook size remains fixed
- stop-gradient at codebook vectors

related:
- adaptive VQ and dynamic codebook methods (codebook expansion, pruning, and vector splitting)

references:
- Balance of Number of Embedding and their Dimensions in Vector Quantization (2024)

### Content Addressing

index lookup and content addressing
expansion and compression

### Spacial Indexes

### Indexing in High-dimensional Space

## Experiments

### Learnable Mapping Table


#### 1D mapping of floating point numbers

initialization:
- select a target function and generate x-y pairs with random x values as dataset, like y=sin(1/x) in [0.01, 1]
- initialize the mapping table with evenly distributed x values and constant y values, x indexed in order

inference:
- given an input x, find its nearest neighbors, output the interpolation of their mapped values as y

training:
- given an input pair (x, y), find nearest neighbors of x, with the difference of the inferenced value and actual value as loss, move their mapped values closer to y with closer points moving faster, update with batches of input
- generate more random points in between if there's a large gap between consecutive x values in the index, or when their mapped values differ greatly, with y values as linear interpolation of mapped values
- merge two points if both x and y values are close enough, or remove the middle point if it's close to the interpolation of it's neighbors, merging could happen less frequently than generation of new points
- stop if the loss becomes small enough




### Combination of RNNs and Transformers (dynamic context with objective on reducing the context size)



### Train a neural network as a program interpreter


### Neural network decomposition

generalization
memorization

### A minimal neural network with expandable deterministic external storage for general tasks

## The Model

### Concept Relations and Concept Space

Abstraction
Combination
Memorization

### Primitive Processes


### Context and Transform

