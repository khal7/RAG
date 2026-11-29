*This project has been created as part of the 42 curriculum by khabouou.*

# RAG against the machine

## Description

**Goal:** answer questions about the vLLM 0.10.1 codebase with a small local
model (Qwen/Qwen3-0.6B), by retrieving the right source snippets first and
generating an answer grounded in them, instead of relying on what the model
memorised.

**Overview:** the project is a Retrieval-Augmented Generation pipeline with
four stages:

1. **Indexing:** `.py`, `.md` and `.txt` files are cut into chunks, each
   keeping its file path and exact character range.
2. **Retrieving:** a BM25 index ranks the chunks for a question and returns
   the top-k source locations.
3. **Augmenting:** the text of the best sources is read from the raw files
   and placed in the model prompt.
4. **Generating:** Qwen3-0.6B writes a short answer using only that context.

Retrieval quality is measured with recall@k, using my own `evaluate`
command and the official moulinette.

## Instructions

**Requirements:** Python 3.10+, [`uv`](https://docs.astral.sh/uv/), and the
vLLM repository placed in `data/raw/vllm-0.10.1`. The question datasets go
in `data/datasets/AnsweredQuestions/` and `data/datasets/UnansweredQuestions/`.

```
make install        # uv sync
make lint           # flake8 + mypy
make clean          # remove caches
make run ARGS='search "hello" --k 3'
make debug          # run under pdb
```

**Commands** (all run as `uv run python -m src <command>`):

| Command | Purpose |
|---|---|
| `index --max_chunk_size 2000` | Chunk `data/raw/` and save `data/processed/chunks.json` |
| `search "<query>" --k 10` | Top-k sources for one query |
| `search_dataset --dataset_path P --k 10 --save_directory D` | Search a whole dataset, write a `StudentSearchResults` JSON |
| `answer "<query>" --k 5` | Answer one query with Qwen and print the sources |
| `answer_dataset --student_search_results_path P --save_directory D [--limit N]` | Add an answer to every question of a results file |
| `evaluate --student_search_results_path P --dataset_path P` | Print recall@1, @3, @5 and @10 |

All input and output paths are CLI arguments. Bad input (empty query,
`k <= 0`, missing or malformed files, missing index, chunk size above 2000)
prints a one-line error instead of a traceback.

**Disk note:** the virtual environment, the uv cache and the Qwen weights
are large. On the campus machines they are redirected to `goinfre` with the
environment variables `UV_PROJECT_ENVIRONMENT`, `UV_CACHE_DIR` and `HF_HOME`.
This is a local setup only; the project itself works with a plain `uv sync`.

## System architecture

```
data/raw/vllm-0.10.1  --index-->  data/processed/chunks.json
                                        |
questions.json --search_dataset--> BM25 index (built in memory) --> results.json
                                        |
results.json --answer_dataset--> raw file text + Qwen3-0.6B --> answers.json
results.json + answer key --evaluate--> recall@1/3/5/10
```

Code layout:

- `src/__main__.py`: the Fire CLI (one function per command).
- `src/chunking/`: `model.py` (pydantic models), `python_chunker.py`,
  `markdown_chunker.py`, `chunker.py` (picks the chunker by extension).
- `src/retrieval/`: `tokenizer.py`, `bm25_index.py` (save, load and build the
  index), `retriever.py` (`search`), `dataset.py` (read question files).
- `src/generation/`: `qwen.py` (load model, generate answers) and
  `context.py` (read the text of a source).
- `src/evaluation.py`: IoU, per-question score and recall@k.

## Chunking strategy

The central rule is that **every chunk is an exact copy of the original
file**: `text[char_start:char_end]`. Chunk text is never rebuilt, so the
reported positions cannot drift. To do this, each file is read untouched
(`newline=""`), a list of line start offsets is computed once, and a chunk is
a range of lines converted to characters. Every chunk is at most
`--max_chunk_size` characters (default and maximum 2000, the grader rejects
longer sources). Empty files produce no chunk.

**Python files** use the standard `ast` module:

- Top-level functions and classes are the natural cut points. Decorators,
  comments and blank lines stay with the node that follows them.
- Small neighbours are merged while they fit in the limit.
- A piece that is too big is split at line ends. A single line longer than
  the limit is cut by characters.
- If a file cannot be parsed (`SyntaxError`, `ValueError`, `RecursionError`),
  it is split by lines instead, so it stays searchable.

**Markdown and text files** use `markdown-it-py` to find headings. It
ignores `#` lines inside code blocks. The file is cut at each heading, small
sections are merged, and big sections are split at line ends. Text before
the first heading is kept as its own section.

Both chunkers were validated on every file of the corpus (1763 `.py`, 206
`.md` and `.txt`): exact copy, no gap between chunks, last chunk ends at the
end of the file, and no chunk over the limit.

## Retrieval method

Retrieval uses **BM25** (`rank_bm25`, Okapi variant), a lexical scoring
function. A word that appears in few chunks counts more than a common word,
and long chunks are not favoured just for being long.

The tokenizer is shared by the index and the queries:

- lowercase words found with a regular expression;
- each word is kept whole, and words containing `_` or `-` are also added
  as pieces (`get_num_tokens` gives `get`, `num`, `tokens`), so a plain-words
  question can match an identifier, and a quoted identifier still matches
  exactly.

Each chunk is indexed with **the words of its text plus the words of its file
path**, so a question mentioning "openai compatible server" can match
`openai_compatible_server.md`. A query is scored against all chunks, the
top k are kept, and each is converted to a `MinimalSource` (file path, first
and last character index), the format expected by the grader.

## Performance analysis

Targets: recall@5 of at least 80% on docs and 50% on code. Final results at
chunk size 2000, confirmed by the official moulinette (`Student data is
valid: True`):

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|---|---|---|
| Docs (100 questions) | 0.620 | 0.770 | 0.820 | 0.830 |
| Code (99 questions) | 0.384 | 0.556 | 0.646 | 0.717 |

**Effect of each improvement** (recall@5, chunk size 2000):

| Change | Docs | Code |
|---|---|---|
| First BM25, words only | 0.790 | 0.384 |
| + split identifiers on `_` | 0.800 | 0.566 |
| + file path words | 0.780 | 0.636 |
| + split on `-` | 0.820 | 0.646 |

Splitting identifiers was the biggest win for code, because questions use
plain words while code uses names like `get_num_tokens`. File path words
helped code a lot and cost docs two questions, which is within the noise of a
100-question set.

**Effect of the chunk size** (final code, recall@k):

| Size | Chunks | Docs @1 | @3 | @5 | @10 | Code @1 | @3 | @5 | @10 |
|---|---|---|---|---|---|---|---|---|---|
| 2000 | 13457 | 0.620 | 0.770 | 0.820 | 0.830 | 0.384 | 0.556 | 0.646 | 0.717 |
| 1500 | 17407 | 0.650 | 0.760 | 0.830 | 0.890 | 0.404 | 0.586 | 0.646 | 0.747 |
| 1000 | 25183 | 0.670 | 0.800 | 0.830 | 0.900 | 0.455 | 0.657 | 0.677 | 0.798 |
| 500 | 48032 | 0.650 | 0.750 | 0.810 | 0.850 | 0.444 | 0.606 | 0.707 | 0.828 |

Smaller chunks help up to a point. Docs recall@5 stays between 0.81 and 0.83
at every size, so docs are not sensitive to it, while docs recall@10 peaks at
1000. Code recall@5 keeps rising as chunks shrink, because a small chunk is
closer to a single function. At 500, chunks carry fewer words, the index is
3.5 times bigger and search is about 4 times slower (about 10 seconds for 100
questions). Differences of 0.01 to 0.02 are one or two questions and should
be treated as noise. All sizes pass both targets. I kept **2000** as the
default because the evaluation runs with it and because smaller chunks also
mean less context per source for the answer model.

**Speed:** indexing the 1969 files takes about 3 seconds, and searching 100
questions takes about 2 seconds (limits: 5 minutes and 90 seconds for 200
questions). Answer generation with Qwen3-0.6B on CPU takes about 13 seconds
per question.

**Answer quality:** answers were checked by reading them against the answer
key. On the first questions they were correct and grounded in the retrieved
text. A 0.6B model sometimes shortens long commands, which is acceptable for
this project.

## Design decisions

- **Exact-copy chunks:** positions are correct by construction, and a
  validation loop over every file checks it.
- **`Chunk` and `MinimalSource` are separate models:** `Chunk` is internal
  and carries the text; `MinimalSource` is the grader's format and carries
  only the location.
- **Index-time enrichment:** identifier pieces and path words are added to
  the indexed words, not to the stored text, so reported spans stay exact.
- **BM25 is rebuilt at start-up** (about 3 seconds) from the saved chunks
  instead of being pickled, which keeps the saved index simple.
- **Qwen loads once per command**, never once per question.
- **Generation settings:** the top 3 sources are used as context, thinking
  mode is disabled, decoding is greedy, and the prompt tells the model to use
  only the context and to say so when the answer is missing.
- **Robustness:** one failing file or question never stops a whole run, and
  failed answers are kept with an empty answer so no question is lost.
- **Own `evaluate`:** it reproduces the moulinette (same IoU threshold of
  0.05) and gives identical numbers.

## Challenges faced

- **Exact offsets.** An early version rebuilt chunk text with
  `"\n".join(...)`, which doubled newlines and broke every position. The fix
  was to always cut from the original text and to validate all files.
- **Silent data loss.** A cleanup of the line splitter removed a branch and
  dropped every line that did not fit, which cut the index from 13457 to
  7973 chunks and docs recall@5 from 0.82 to 0.63. The recall check exposed
  it, and a randomized test now verifies that splitting never loses text.
- **Stale results.** Scoring an old results file, or an index built at
  another chunk size, gave misleading recall (0.60 instead of 0.82). The rule
  is to re-run `search_dataset` after any `index` or tokenizer change, and to
  check the chunk count.
- **Unparseable Python files.** `ast.parse` can fail on broken files, null
  bytes or very deep nesting. These files fall back to line splitting.
- **Disk quota.** The virtual environment and model weights do not fit in the
  home folder, so they live in `goinfre`.

## Example usage

```
uv run python -m src index --max_chunk_size 2000
# Ingestion complete! Indices saved under data/processed/

uv run python -m src search "What hardware platforms does vLLM support?" --k 3

uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
# Recall@1: 0.620  Recall@3: 0.770  Recall@5: 0.820  Recall@10: 0.830

uv run python -m src answer "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" --k 5

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions \
  --limit 3
```

## Resources

- vLLM documentation: https://docs.vllm.ai
- S. Robertson and H. Zaragoza, *The Probabilistic Relevance Framework:
  BM25 and Beyond*
- Documentation of `rank_bm25`, `markdown-it-py`, `pydantic`, `python-fire`,
  `tqdm` and `transformers`
- Qwen3 model card on Hugging Face: https://huggingface.co/Qwen/Qwen3-0.6B
- Python documentation for the `ast` module

**Use of AI.** I used an AI assistant as a tutor and reviewer. It explained
concepts (character offsets, BM25, recall@k, IoU), reviewed code that I wrote,
 out bugs, suggested test commands and wrote the docstrings. I wrote
and tested the chunkers, the retrieval, the evaluation and the CLI step by
step, and I verified every result with my own validation loops and the
official moulinette.

