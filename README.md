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

I would attempt to design the language model this way, which has an embedding that represents concepts according to their natural similarities, an explicit and adaptive memory storing related concepts of a concept beyond the natural similarities which is shaped during learning, a bounded and dynamic context storing the active concepts at run-time, and a transformer that selects related concepts in the context and retrieves or forms new concepts. The keys issues now seem to be the trainable mapping as the memory, the representation of concepts and natural transforms of concepts.

## Related Topics and Results

### Embedding

properties:
- each expression maps to a high-dimensional embedding vector
- semantically similar expressions map to close embedding vectors
- cosine similarity used for calculating vector similarity

critiques:
- there might be relation between

### Vector Indexing

Approximate Nearest Neighbor (ANN)

methods:
- HNSW
- IVF
- Product Quantization (PQ)

projects:
- FAISS
- Pinecone
- Chroma
- Weaviate
- Milvus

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

#### KV-Cache Eviction

#### Dynamic Memory Compression

#### Recurrent Transformers

#### Mixture of Experts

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

## Experiments

### Adaptive Mapping Table

Neural networks compose basic linear and non-linear functions to approximate an arbitrary function, and the approximation ability is determined by the number of basic functions and the way of composition that forms the network. The network's structure is fixed before it is being trained, and the training and inference involves calculation with every parameter.

A function can also be approximated by a mapping table, which could grow when more details are added, while training and inference only involve a local search or update. For a continuous and smooth function, the mapping table could be pruned under interpolation. For a discrete function, the mapping table could keep the individual mappings with minimal effort to put or retrieve them.

Mapping tables could be combined with neural networks. While neural networks handle generalization tasks more easily, mapping tables handle pure memorization tasks. Both neural networks and mapping tables are initialized with random data. The entries of the mapping table connected to outputs and inputs of neural networks could be drifting during training, and the upstream gradient doesn't pass through the mapping table, while the mapping tables provides it's own gradients for it's input neurons.

Detailed descriptions and experiments about adaptive mapping table and its composition with neural networks are to be found at [](mapping/) subfolder.

It is to be assumed that there exists initial random connections between different regions in the human brain and their connections get strengthened when both are activated, thus new memories are formed. More random connections could be generated to accommodate for further learning. This process likely doesn't involve gradients at all, and the generalization networks connected to the mapping could be pre-trained.

### Combination of RNNs and Transformers (dynamic context with objective on reducing the context size)



### Train a neural network as a program interpreter


### Neural network decomposition

generalization
memorization

### A minimal neural network with expandable deterministic external storage for general tasks

## The Model

### Introduction

#### Concept Relation and Concept Space

Abstraction
Composition
Memorization

#### Context and Transform

#### Primitive Process


### Architecture

#### Input

#### Abstraction

#### Attention

#### Memorization

#### Output
