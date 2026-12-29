"""
This module provides the Memory class that represents a memory storage system
for text and associated metadata, with functionality for saving, searching, and
managing memory entries.
"""
# pylint: disable = line-too-long, trailing-whitespace, trailing-newlines, line-too-long, missing-module-docstring, import-error, too-few-public-methods, too-many-instance-attributes, too-many-locals

from contextlib import contextmanager
from typing import List, Dict, Any, Union
import itertools

from .chunking import Chunker
from .embedding import BaseEmbedder, Embedder
from .vector_search import VectorSearch
from .storage import Storage


class Memory:
    """
    Memory class represents a memory storage system for text and associated metadata.
    It provides functionality for saving, searching, and managing memory entries.
    """

    def __init__(
        self,
        memory_file: str = None,
        chunking_strategy: dict = None,
        embeddings: Union[BaseEmbedder, str] = "normal",
    ):
        """
        Initializes the Memory class.

        :param memory_file: a string containing the path to the memory file. (default: None)
        :param chunking_strategy: a dictionary containing the chunking mode (default: {"mode": "sliding_window"}).
        :param embedding_model: a string containing the name of the pre-trained model to be used for embeddings (default: "sentence-transformers/all-MiniLM-L6-v2").
        """
        self.memory_file = memory_file

        self.memory = []
        self.metadata_memory = []
        if memory_file is not None:
            self._load(memory_file)

        if chunking_strategy is None:
            chunking_strategy = {"mode": "sliding_window"}
        self.chunker = Chunker(chunking_strategy)

        # Continue numbering after any loaded entries.
        self.metadata_index_counter = len(self.metadata_memory)
        self.text_index_counter = max((entry["text_index"] for entry in self.memory), default=-1) + 1

        if isinstance(embeddings, str):
            self.embedder = Embedder(embeddings)
        elif isinstance(embeddings, BaseEmbedder):
            self.embedder = embeddings
        else:
            raise TypeError("Embeddings must be an Embedder instance or string")

        self.vector_search = VectorSearch()

    def save(
        self,
        texts,
        metadata: Union[List, List[dict], None] = None,
        memory_file: str = None,
    ):
        """
        Saves the given texts and metadata to memory.

        :param texts: a string or a list of strings containing the texts to be saved.
        :param metadata: a dictionary or a list of dictionaries containing the metadata associated with the texts.
        :param memory_file: a string containing the path to the memory file. (default: None)
        """

        if isinstance(texts, tuple):
            texts = list(texts)
        elif not isinstance(texts, list):
            texts = [texts]

        if metadata is None:
            metadata = []
        elif isinstance(metadata, tuple):
            metadata = list(metadata)
        elif not isinstance(metadata, list):
            metadata = [metadata]

        # Extend metadata to be the same length as texts, if it's shorter.
        metadata = metadata + [{} for _ in range(len(texts) - len(metadata))]

        if memory_file is None:
            memory_file = self.memory_file

        # Texts without chunks cannot be found, so neither they nor their metadata are stored.
        chunked = [(self.chunker(text), meta) for text, meta in zip(texts, metadata)]
        chunked = [(chunks, meta) for chunks, meta in chunked if chunks]
        text_chunks = [chunks for chunks, _ in chunked]
        metadata = [meta for _, meta in chunked]

        flatten_chunks = list(itertools.chain.from_iterable(text_chunks))
        embeddings = iter(self.embedder.embed_text(flatten_chunks) if flatten_chunks else [])

        new_entries = [
            {
                "chunk": chunk,
                "embedding": next(embeddings),
                "metadata_index": self.metadata_index_counter + i,
                "text_index": self.text_index_counter + i,
            }
            for i, chunks in enumerate(text_chunks)
            for chunk in chunks
        ]

        entry_count = len(self.memory)
        metadata_count = len(self.metadata_memory)
        self.memory.extend(new_entries)
        self.metadata_memory.extend(metadata)
        try:
            self._persist(memory_file)
        except BaseException:
            del self.memory[entry_count:]
            del self.metadata_memory[metadata_count:]
            raise

        self.metadata_index_counter += len(metadata)
        self.text_index_counter += len(metadata)

    def search(
        self, query: str, top_n: int = 5, unique: bool = False, batch_results: str = "flatten"
    ) -> List[Dict[str, Any]]:
        """
        Searches for the most similar chunks to the given query in memory.

        :param query: a string containing the query text.
        :param top_n: the number of most similar chunks to return. (default: 5)
        :param unique: chunks are filtered out to unique texts (default: False)
        :param batch_results: if input is list of queries, results can use "flatten" or "diverse" algorithm
        :return: a list of dictionaries containing the top_n most similar chunks and their associated metadata.
        """

        if isinstance(query, list):
            query_embedding = self.embedder.embed_text(query)
        else:
            query_embedding = self.embedder.embed_text([query])[0]

        embeddings = [entry["embedding"] for entry in self.memory]
        if len(embeddings) == 0:
            return []

        indices = self.vector_search.search_vectors(query_embedding, embeddings, top_n, batch_results)
        if unique:
            unique_indices = []
            seen_text_indices = set()  # Change the variable name
            for i in indices:
                text_index = self.memory[i[0]][
                    "text_index"
                ]  # Use text_index instead of metadata_index
                if (
                    text_index not in seen_text_indices
                ):  # Use seen_text_indices instead of seen_meta_indices
                    unique_indices.append(i)
                    seen_text_indices.add(
                        text_index
                    )  # Use seen_text_indices instead of seen_meta_indices
            indices = unique_indices

        results = [
            {
                "chunk": self.memory[i[0]]["chunk"],
                "metadata": self.metadata_memory[self.memory[i[0]]["metadata_index"]],
                "distance": i[1],
            }
            for i in indices
        ]

        return results

    def clear(self):
        """
        Clears the memory.
        """
        with self._restore_on_error():
            self.memory = []
            self.metadata_memory = []
            self.metadata_index_counter = 0
            self.text_index_counter = 0
            self._persist(self.memory_file)

    def dump(self):
        """
        Prints the contents of the memory.
        """
        for entry in self.memory:
            print("Chunk:", entry["chunk"])
            print("Embedding Length:", len(entry["embedding"]))
            print("Metadata:", self.metadata_memory[entry["metadata_index"]])
            print("-" * 40)

        print("Total entries: ", len(self.memory))
        print("Total metadata: ", len(self.metadata_memory))

    def _load(self, memory_file):
        """
        Loads entries and metadata from the memory file.
        """
        data = Storage(memory_file).load_from_disk()
        if len(data) == 0:
            return
        if len(data) != 1 or not isinstance(data[0], dict) or not {"memory", "metadata"} <= data[0].keys():
            raise ValueError(
                f"Unsupported memory file format: {memory_file}. "
                "It may be from an older version; save its texts again into a new file."
            )
        self.memory = data[0]["memory"]
        self.metadata_memory = data[0]["metadata"]

    def _persist(self, memory_file):
        """
        Writes the memory to the given file, if any.
        """
        if memory_file is not None:
            Storage(memory_file).save_to_disk([{"memory": self.memory, "metadata": self.metadata_memory}])

    @contextmanager
    def _restore_on_error(self):
        """
        Restores the memory if the block raises. The block must replace the lists, not modify them.
        """
        state = (self.memory, self.metadata_memory, self.metadata_index_counter, self.text_index_counter)
        try:
            yield
        except BaseException:
            self.memory, self.metadata_memory, self.metadata_index_counter, self.text_index_counter = state
            raise
