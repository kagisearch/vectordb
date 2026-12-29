# VectorDB


VectorDB is a simple, lightweight, fully local, end-to-end solution for using embeddings-based text retrieval.

Thanks to its low latency and small memory footprint, VectorDB is used to power AI features inside [Kagi Search](https://kagi.com).

Check an [example Colab notebook](https://colab.research.google.com/drive/1pecKGCCru_Jvx7v0WRNrW441EBlcS5qS#scrollTo=Eh6o8m7d8eOk) where this is used to filter the content of [Kagi Small Web](https://kagi.com/smallweb) RSS feed based on stated user interests.

## Features

- Text chunking, embeddings and vector search in one small package, with no server to run
- Filter searches by metadata, or look up texts by metadata alone
- Get the text around each match with `context`
- Update or delete saved texts
- Save to a single file; a failed save keeps the previous contents
- Choose a built-in embedding model, any Sentence Transformers model from HuggingFace, or your own embedder

## Installation

To install VectorDB, use pip:

```
pip install vectordb2
```

The `fast` and `multilingual` embeddings also need TensorFlow:

```
pip install 'vectordb2[tensorflow]'
```

This extra cannot be installed on Windows with Python 3.12 or 3.13, because `tensorflow-text` has no wheels for them. The other embeddings work there without it.

Note: the package is named `vectordb2`, but is imported as `vectordb`. The PyPI package named `vectordb` is a different project that uses the same import name. If `from vectordb import Memory` fails with an ImportError, run `pip uninstall vectordb vectordb2` and install `vectordb2` again.

## Usage

Quick example that loads data into memory, and runs retrieval. All data is handled locally, including embeddings and vector search. The embedding model is downloaded the first time it is used.

```python
from vectordb import Memory

# Memory is where all content you want to store/search goes.
memory = Memory()

memory.save(
    ["apples are green", "oranges are orange"],  # save your text content. for long text we will automatically chunk it
    [{"url": "https://apples.com"}, {"url": "https://oranges.com"}], # associate any kind of metadata with it (optional)
)

# Search for top n relevant results, automatically using embeddings
query = "green"
results = memory.search(query, top_n = 1)

print(results)
```

This returns the chunks with the added metadata and the vector distance, where 0 is an exact match and higher means further apart. It is the squared Euclidean distance between the embeddings. Its scale depends on the embedding model, so do not reuse a distance cutoff from one model with another.

```json
[
  {
    "chunk": "apples are green",
    "metadata": {"url": "https://apples.com"},
    "distance": 0.41
  }
]
```

### Filter, update and delete by metadata

```python
from vectordb import Memory

memory = Memory(memory_file="notes.pkl", chunking_strategy={"mode": "paragraph"})

memory.save(
    ["Cats sleep a lot.\n\nThey hunt at night.\n\nKittens drink milk.", "Dogs love long walks."],
    [{"file": "cats.txt", "type": "pet"}, {"file": "dogs.txt", "type": "pet"}],
)

# Only search texts with matching metadata, and include 1 chunk on each side of the match
result = memory.search("hunting", top_n=1, metadata={"file": "cats.txt"}, context=1)[0]
print(result["chunk"])    # They hunt at night.
print(result["context"])  # all three paragraphs

# Look up texts by metadata, without a query
pets = memory.search(None, metadata={"type": "pet"})

# Replace a text, then delete it
memory.update({"file": "dogs.txt"}, "Dogs bark at strangers.", {"file": "dogs.txt", "type": "pet"})
memory.delete({"file": "dogs.txt"})
```

## Options


### `Memory(memory_file=None, chunking_strategy={"mode": "sliding_window"}, embeddings="normal")`


- `memory_file`: *Optional.* Path to the memory file. If provided, memory will persist to disk and be loaded from and saved to this file. The directory must be writable. Files are read with Python's `pickle`, so only open files you trust.
- `chunking_strategy`: *Optional.* Dictionary containing the chunking mode.
  
   Options:\
  `{'mode':'sliding_window', 'window_size': 240, 'overlap': 8}`   (default)\
  `{'mode':'paragraph'}`
- `embeddings`: *Optional.* 
  
   Options:\
   `fast` - Uses Universal Sentence Encoder 4 (needs `vectordb2[tensorflow]`)\
   `normal` - Uses "BAAI/bge-small-en-v1.5" (default)\
   `best` - Uses "BAAI/bge-base-en-v1.5"\
   `multilingual` - Uses Universal Sentence Encoder Multilingual Large 3 (needs `vectordb2[tensorflow]`)


   You can also specify a custom HuggingFace model by name eg. `TaylorAI/bge-micro-v2`. See also [Pretrained models](https://www.sbert.net/docs/pretrained_models.html) and [MTEB](https://huggingface.co/spaces/mteb/leaderboard).

   To use your own model, pass an instance of a `vectordb.embedding.BaseEmbedder` subclass. Its `embed_text(chunks)` method takes a list of strings and returns one vector per string.

### `Memory.save(texts, metadata, memory_file=None)`

Save content to memory. Metadata will be automatically optimized to use less resources.

- `texts`: *Required.*  Text or list of texts to be saved.
- `metadata`: *Optional.* Metadata or list of metadata associated with the texts.
- `memory_file`: *Optional.* Path to persist the memory file. By default, the `memory_file` given to `Memory` is used.

### `Memory.search(query, top_n=5, unique=False, batch_results="flatten", metadata=None, context=0)`

Search inside memory.

- `query`: *Required.* Query text or list of queries (see `batch_results` option below for handling results for a list). Pass `None` together with `metadata` to search by metadata only; results then have a distance of `None`.
- `top_n`:  *Optional.* Number of most similar chunks to return (default: 5).
- `unique`:  *Optional.* Return only chunks from unique original texts (additional chunks coming from the same text will be ignored). Note this may return fewer chunks than requested (default: False).
- `batch_results`:  *Optional.* When input is a list of queries, output algorithm can be "flatten" or "diverse". Flatten returns true nearest neighbours across all input queries, meaning all results could come from just one query. "diverse" attempts to spread out the results, so that each query's nearest neighbours are equally added (nearest first across all queries, then 2nd nearest and so on). (default: "flatten")
- `metadata`: *Optional.* Dictionary; only texts whose metadata has all of these values are searched, eg. `{"url": "https://apples.com"}`. Values are compared with `==`, so use plain values, not arrays.
- `context`: *Optional.* When above 0, each result also has a `context`: the matching chunk joined with up to this many chunks before and after it from the same text. `chunk` is still the exact match. Useful for searching small chunks but getting more text back (default: 0). Texts saved with 0.2.1 or earlier in sliding window mode can have words repeated where chunks overlap.

### `Memory.delete(metadata)`

Deletes all texts whose metadata has all of the given values. Returns the number of deleted texts.

Warning: up to version 0.1.9, saving to a memory file after reopening it linked the new texts to the wrong metadata. Those links cannot be repaired, so `delete` and `update` can remove the wrong texts, and `context` can mix texts. Rebuild such files from the original texts first.

### `Memory.update(metadata, texts, new_metadata)`

Replaces all texts whose metadata has all of the given values with new texts and metadata. Raises `ValueError` if nothing matches.

```python
matches = memory.search(None, top_n=1, metadata={"path": path})
if not matches:
    memory.save(text, {"path": path, "hash": new_hash})
elif matches[0]["metadata"]["hash"] != new_hash:
    memory.update({"path": path}, text, {"path": path, "hash": new_hash})
```

### `Memory.clear()`

Deletes everything from memory. If a `memory_file` is set, its contents are deleted too.


### `Memory.dump()`

Prints the contents of the memory.


## Example

```python
from vectordb import Memory

memory = Memory(
    chunking_strategy={"mode": "sliding_window", "window_size": 128, "overlap": 16}, embeddings='TaylorAI/bge-micro-v2'
)

texts = [
    """
Machine learning is a method of data analysis that automates analytical model building.

It is a branch of artificial intelligence based on the idea that systems can learn from data,
identify patterns and make decisions with minimal human intervention.

Machine learning algorithms are trained on data sets that contain examples of the desired output. For example, a machine learning algorithm that is used to classify images might be trained on a data set that contains images of cats and dogs.
Once an algorithm is trained, it can be used to make predictions on new data. For example, the machine learning algorithm that is used to classify images could be used to predict whether a new image contains a cat or a dog.

Machine learning algorithms can be used to solve a wide variety of problems. Some common applications of machine learning include:

Classification: Categorizing data into different groups. For example, a machine learning algorithm could be used to classify emails as spam or not spam.

Regression: Predicting a continuous value. For example, a machine learning algorithm could be used to predict the price of a house.

Clustering: Finding groups of similar data points. For example, a machine learning algorithm could be used to find groups of customers with similar buying habits.

Anomaly detection: Finding data points that are different from the rest of the data. For example, a machine learning algorithm could be used to find fraudulent credit card transactions.

Machine learning is a powerful tool that can be used to solve a wide variety of problems. As the amount of data available continues to grow, machine learning is likely to become even more important in the future.
""",
    """
Artificial intelligence (AI) is the simulation of human intelligence in machines
that are programmed to think like humans and mimic their actions.

The term may also be applied to any machine that exhibits traits associated with
a human mind such as learning and problem-solving.

AI research has been highly successful in developing effective techniques for solving a wide range of problems, from game playing to medical diagnosis.

However, there is still a long way to go before AI can truly match the intelligence of humans. One of the main challenges is that human intelligence is incredibly complex and poorly understood.

Despite the challenges, AI is a rapidly growing field with the potential to revolutionize many aspects of our lives. Some of the potential benefits of AI include:

Increased productivity: AI can be used to automate tasks that are currently performed by humans, freeing up our time for more creative and fulfilling activities.

Improved decision-making: AI can be used to make more informed decisions, based on a wider range of data than humans can typically access.

Enhanced creativity: AI can be used to generate new ideas and solutions, beyond what humans can imagine on their own.
Of course, there are also potential risks associated with AI, such as:

Job displacement: As AI becomes more capable, it is possible that it will displace some human workers.

Weaponization: AI could be used to develop new weapons that are more powerful and destructive than anything we have today.

Loss of control: If AI becomes too powerful, we may lose control over it, with potentially disastrous consequences.

It is important to weigh the potential benefits and risks of AI carefully as we continue to develop this technology. With careful planning and oversight, AI has the potential to make the world a better place. However, if we are not careful, it could also lead to serious problems.
""",
]

metadata_list = [
    {
        "title": "Introduction to Machine Learning",
        "url": "https://example.com/introduction-to-machine-learning",
    },
    {
        "title": "Introduction to Artificial Intelligence",
        "url": "https://example.com/introduction-to-artificial-intelligence",
    },
]

memory.save(texts, metadata_list)

query = "What is the relationship between AI and machine learning?"
results = memory.search(query, top_n=3, unique=True)
print(results)

# two results will be returned as unique param is set to True
```

Output:
```json
[
  {
    "chunk": "Artificial intelligence (AI) is the simulation of human intelligence in machines that are programmed to think like humans and mimic their actions. The term may also be applied to any machine that exhibits traits associated with a human mind such as learning and problem-solving. AI research has been highly successful in developing effective techniques for solving a wide range of problems, from game playing to medical diagnosis. However, there is still a long way to go before AI can truly match the intelligence of humans. One of the main challenges is that human intelligence is incredibly complex and poorly understood. Despite the challenges, AI is a rapidly growing field with the potential to revolutionize many aspects of our lives. Some of the potential benefits of AI include: Increased",
    "metadata": {
      "title": "Introduction to Artificial Intelligence",
      "url": "https://example.com/introduction-to-artificial-intelligence"
    },
    "distance": 15.94
  },
  {
    "chunk": "Machine learning is a method of data analysis that automates analytical model building. It is a branch of artificial intelligence based on the idea that systems can learn from data, identify patterns and make decisions with minimal human intervention. Machine learning algorithms are trained on data sets that contain examples of the desired output. For example, a machine learning algorithm that is used to classify images might be trained on a data set that contains images of cats and dogs. Once an algorithm is trained, it can be used to make predictions on new data. For example, the machine learning algorithm that is used to classify images could be used to predict whether a new image contains a cat or a dog. Machine learning algorithms can be used",
    "metadata": {
      "title": "Introduction to Machine Learning",
      "url": "https://example.com/introduction-to-machine-learning"
    },
    "distance": 16.75
  }
]

```

## Embeddings performance analysis


We constantly evaluate embedding models using standardized benchmarks (higher is better). Average latency is measured locally on CPU (lower is better). Benchmark data pulled from [MTEB](https://huggingface.co/spaces/mteb/leaderboard). 



| Model                                         | Latency  | Benchmark 1 | Benchmark 2 | Benchmark 3 | Benchmark 4 |
|-----------------------------------------------|----------|-------------|-------------|-------------|-------------|
| all-mpnet-base-v2                              | 6.12 s   | 80.28       | 65.07       | 43.69       | 83.04       |
| all-MiniLM-L6-v2                               | 1.14 s   | 78.9        | 63.05       | 42.35       | 82.37       |
| BAAI/bge-large-en-v1.5                         | 20.8 s   | 83.11       | 75.97       | 46.08       | 87.12       |
| BAAI/bge-base-en-v1.5                          | 6.48 s   | 82.4        | 75.53       | 45.77       | 86.55       |
| BAAI/bge-small-en-v1.5                         | 1.85 s   | 81.59       | 74.14       | 43.82       | 84.92       |
| TaylorAI/bge-micro-v2                          | 0.671 s  | 78.65       | 68.04       | 39.18       | 82.81       |
| TaylorAI/gte-tiny                              | 1.25 s   | 80.46       | 70.35       | 42.09       | 82.83       |
| thenlper/gte-base                              | 6.28 s   | 82.3        | 73.01       | 46.2        | 84.57       |
| thenlper/gte-small                             | 2.14 s   | 82.07       | 72.31       | 44.89       | 83.54       |
| universal-sentence-encoder-large/5             | 0.769 s  | 74.05       | 67.9        | 37.82       | 79.53       |
| universal-sentence-encoder-multilingual-large/3| 1.02 s   | 75.35       | 65.78       | 35.06       | 79.62       |
| universal-sentence-encoder-multilingual/3      | 0.162 s  | 75.39       | 63.42       | 34.82       | 75.43       |
| universal-sentence-encoder/4                   | 0.019 s  | 72.04       | 64.45       | 35.71       | 76.23       |

*Relative embeddings latency on CPU*
![Embeddings Latency on CPU](https://raw.githubusercontent.com/kagisearch/vectordb/main/images/speed_cpu.png)

*Relative embeddings latency on GPU*
![Embeddings Latency on GPU](https://raw.githubusercontent.com/kagisearch/vectordb/main/images/speed_gpu.png)


![Embeddings Quality](https://raw.githubusercontent.com/kagisearch/vectordb/main/images/quality.png)

![Scatter of Embeddings](https://raw.githubusercontent.com/kagisearch/vectordb/main/images/scatter.png)



## Vector search performance analysis

VectorDB is also optimized for speed of retrieval. It uses [Faiss](https://github.com/facebookresearch/faiss) by default. If the optional [mrpt](https://github.com/vioshyvo/mrpt) library is installed, it is used automatically for searches over 3000 or more chunks. To install it:

```
pip install git+https://github.com/vioshyvo/mrpt/
```

![Vector search engine comparison](https://raw.githubusercontent.com/kagisearch/vectordb/main/images/comparison.png)

## License

MIT License.
