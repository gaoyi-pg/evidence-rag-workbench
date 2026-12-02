# Evidence RAG Workbench

A Chinese technical question-answering experiment with an inspectable evidence trail. Given a question, the service retrieves three passages from a 50-note corpus, checks a threshold learned on separate calibration questions and asks a configurable generator to cite its evidence. The repository includes the original Chinese notes, question labels, per-question rankings and a reproducible CPU benchmark. English documentation accompanies the Chinese retrieval material.

## Reproduce the benchmark

Use Python 3.11 in a virtual environment and run these commands from the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python rag_eval.py --allow-download --output local-results-first.json
```

The first benchmark run downloads a pinned revision of `BAAI/bge-small-zh-v1.5`. Later runs use the local Hugging Face cache. Run `python rag_eval.py --output local-results-repeat.json` offline. `--model-path PATH` accepts a local Sentence Transformers model directory. Each run writes a new file. Weights are distributed separately by the model publisher. Test cases use a mock generator transport and need no embedding download or API credentials.

## Results

The included [run report](results/benchmark.json) was generated with the published scripts and CPU weights, revision `7999e1d3359715c523056ef9478215996d62a620`. The corpus includes Python, ML, signal processing, API and retrieval notes. The 12 calibration questions determine the gate threshold by maximizing balanced accuracy for detecting answerability. Scores tied on the calibration set use the higher threshold. The held-out split contains 8 direct questions, 8 paraphrases and 8 out-of-scope questions. Each answerable question has one labeled relevant note.

| Evaluation metric | With BGE query instruction | Without query instruction |
| --- | ---: | ---: |
| Raw top-1 hits, answerable | 14/16 | 15/16 |
| Raw Recall@3, answerable | 16/16 | 16/16 |
| Raw MRR@3, answerable | 0.9271 | 0.9688 |
| Correct top-1 hits after gating | 14/16 | 14/16 |
| Out-of-scope questions rejected | 7/8 | 7/8 |
| Answerable questions rejected | 1/16 | 1/16 |
| Calibrated cosine threshold | 0.564697 | 0.574449 |

MRR@3 averages the reciprocal rank of the first relevant passage across the 16 answerable questions, with a zero for misses. Recall@3 counts whether the labeled passage appeared anywhere in the top three, before gating. The ablation reuses the same documents and question splits and recalibrates each variant independently. Removing the instruction moved one additional gold document into first place. Both variants rejected one answerable question. This small, hand-labeled benchmark measures retrieval and rejection for this corpus. Generated-answer factuality was not scored.

## Ask a question

After caching the model, run `python service.py`. Open `http://127.0.0.1:8000/docs`, choose `POST /ask` and send, for example:

```json
{"question": "NumPy 的 stack 和 concatenate 有什么区别？"}
```

The default generator quotes the highest-ranked passage and attaches its ID. This offline demo exercises retrieval, the score gate and the HTTP response. To enable model-written answers, set `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL` (for example `deepseek-flash`) in the environment and run `python service.py --generator deepseek`. Requests that pass the gate send the question and the three selected passages to DeepSeek. The adapter asks for JSON with inline source markers and a list of source IDs. The server rejects unknown IDs and mismatched markers. It also accepts a model abstention. These checks validate the references; a reviewer still needs to check whether a cited passage supports the answer. The provider adapter was tested with mocked HTTP responses only.

The default service uses the original query instruction and its calibrated gate. For a custom local model, run the evaluator with that same directory and pass `--model-path PATH --report local-results-custom.json` to the service. If you change the corpus or embeddings, recalibrate the threshold before using the service.

## How the project evolved

The earlier study script already normalized BGE vectors, ranked by exact dot product and calibrated the gate on a separate split. Those routines and the Chinese learning data are retained in `rag_eval.py` and `data/`. The release adds MRR@3, a query-instruction ablation, a configurable DeepSeek adapter and tests of citation integrity and abstention. In the instruction run, Q26 retrieved its labeled timeout note in third place and accepted a different top passage. Q34, whose answer is absent, passed the gate. Their rankings can be inspected in the report.

[Model card](https://huggingface.co/BAAI/bge-small-zh-v1.5) · [DeepSeek API](https://api-docs.deepseek.com/api/create-chat-completion/) · [MIT license](LICENSE)
