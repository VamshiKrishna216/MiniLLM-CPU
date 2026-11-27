# MiniLLM-CPU

A character-level GPT trained from random initialization on CPU. It has four
causal Transformer blocks, four attention heads per block, 128-dimensional
embeddings, a 128-character context and a tied input/output embedding matrix.
The feed-forward layers use 640 hidden units, bringing the total to 953,728
trainable parameters.
The training and generation commands run offline after setup.

## Windows setup

Use 64-bit Python 3.11. Run these commands from PowerShell in the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda)"
```

The version should end in `+cpu` and the CUDA build should print `None`.
Double-click `MiniLLM-CPU.cmd` to open the menu. The launcher also accepts CLI
arguments.

```powershell
.\MiniLLM-CPU.cmd generate "Alice said" --temperature 0.8 --tokens 200 --seed 42
```

Temperature 0 selects the most likely character at each step. Higher values
increase variation. Each step uses up to the most recent 128 characters.
The weights capture patterns from a single novel. Expect invented words,
repetition, and short stretches of readable prose.

## Train, pause and resume

The launcher menu trains and resumes under `runs/local`. The Generate option
uses its completed weights when available and the bundled weights otherwise.
Use the CLI to set your own run and output paths.

```powershell
.\MiniLLM-CPU.cmd train --run runs/experiment --output runs/experiment/model.pt
.\MiniLLM-CPU.cmd train --run runs/experiment --output runs/experiment/model.pt --resume
```

Use Ctrl+C once and wait for the checkpoint confirmation. To pause from another
PowerShell window, create a file called `pause` in the run directory. For the
launcher menu, run `New-Item runs/local/pause -ItemType File -Force`. Training
finishes the current update, consumes the pause file and saves a checkpoint.
The checkpoint stores the weights, AdamW state, sampling RNG, step and loss
history. Use the same corpus, seed and batch size to resume. `--steps` specifies
the total target, including completed steps. Use a different `--run` and
`--output` for an independent experiment.

Training uses FP32, fused AdamW, gradient clipping and PyTorch causal scaled
dot-product attention. Character IDs are stored as bytes and only the current
batch is converted to integer indexes. Training defaults to two intra-op
threads and one inter-op thread. Lower `--threads` or `--batch-size` if you want
to leave more resources available for other apps. The printed ETA estimates
remaining optimizer time, with extra time for validation and disk writes.

Checkpoints and the live loss CSV are stored in the selected run directory.
A completed run exports weights and tokenizer metadata to `artifacts/model.pt`.
Validation uses eight fixed, seeded batches from the final 10% of the novel.
The first 90% is used for training, with no windows crossing the split.

## Dataset and license

`data/alice.txt` contains the novel *Alice's Adventures in Wonderland* by Lewis
Carroll (1865), public domain in the United States. The preparation script
extracts the novel, strips ebook front and back matter, and normalizes
punctuation and line endings to ASCII/LF.

- [Project Gutenberg ebook 11 and copyright status](https://www.gutenberg.org/ebooks/11)
- [GITenberg text used to build the dataset](https://github.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/blob/master/11-0.txt)

To reproduce it, save that raw source as `alice-download.txt` and run
`python prepare_data.py alice-download.txt`. The source SHA-256 is
`49a0b2726606e1290ac03a63978fa1dd1bd38a8d805704d98265f393533ea094`.
The normalized corpus SHA-256 is
`3ba239d3d06b4c1e8eee2aefec47811903bb0c5047ab2b2e8c616cb4e216ae48`.
The project code and distributed weights are offered under the MIT license.

## Tests and benchmark

```powershell
.\.venv\Scripts\python.exe test_minillm.py -v
.\MiniLLM-CPU.cmd train --steps 30 --warmup 5 --run runs/benchmark --benchmark artifacts/benchmark.json
```

The benchmark times optimizer updates after warmup and reports processed
character tokens per second. The Windows 11 benchmark used an Intel Core
i5-1335U, PyTorch 2.9.0+cpu, batch size 8, five warmup steps and 30 timed steps.

| Intra-op threads | Character tokens per second |
| ---: | ---: |
| [1](artifacts/benchmark-1.json) | 7,876 |
| [2](artifacts/benchmark-2.json) | 12,513 |
| [4](artifacts/benchmark-4.json) | 9,005 |
| [6](artifacts/benchmark-6.json) | 11,995 |

The [fastest benchmark](artifacts/benchmark.json) used two threads. See
[training.csv](artifacts/training.csv) for the completed 2,500-step run.
The run used seed 42, two threads and a batch size of 8. Validation loss
fell from 4.638 to 1.678 nats per character. The final 100-step mean training
loss was 1.526. The [exported weights](artifacts/model.pt) are 3,829,203 bytes
with SHA-256
`fb77b5804c3739f02a1678153385494fb9a9809e663ee69ca46801b30c8e1a23`.

## Ollama and OpenAI clients

MiniLLM-CPU uses a fixed ASCII character vocabulary plus one unknown ID.
Each out-of-alphabet character maps to that ID, which is masked during
generation. Its learned absolute positions restart at zero whenever the
latest 128 characters are evaluated. The GPT-2 GGUF graph has a similar
tensor layout, but stock runtime tokenization and context handling do not
reproduce those rules. A native GGUF import has no documented configuration
for all of them. See the [Ollama import guide](https://docs.ollama.com/import),
[GPT-2 graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/gpt2.cpp)
and [runtime tokenizer](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp).

The local FastAPI service loads the original PyTorch weights and uses the
same sampler as the CLI. Install the server dependencies in the existing
virtual environment and start the Windows launcher.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-server.txt
.\start_server.bat
```

The service listens on loopback at `http://127.0.0.1:11435`. Use
`start_server.bat --port 11436` to choose a different port, or
`--weights runs/local/model.pt` to serve a different MiniLLM-CPU export.
Use Ctrl+C to stop the server. Local clients need no credentials. For an
OpenAI SDK that requires a key, supply a placeholder such as `local`.

| Client | Base URL | Model | Endpoints |
| --- | --- | --- | --- |
| Ollama | `http://127.0.0.1:11435` | `minillm-cpu:latest` | `/api/tags`, `/api/show`, `/api/generate`, `/api/chat` |
| OpenAI | `http://127.0.0.1:11435/v1` | `minillm-cpu` | `/v1/models`, `/v1/completions`, `/v1/chat/completions` |

A PowerShell example with Ollama-style streaming and a seeded sample follows.

```powershell
$base = 'http://127.0.0.1:11435'
$env:OLLAMA_HOST = $base
ollama list
ollama run minillm-cpu "Alice said"
$body = @{ model = 'minillm-cpu'; prompt = 'Alice said'; stream = $true
    options = @{ num_predict = 80; temperature = 0.8; seed = 42 } } | ConvertTo-Json
$body | curl.exe --no-buffer -sS "$base/api/generate" -H "Content-Type: application/json" --data-binary '@-'
```

The OpenAI-style API also accepts plain-text chat messages.

```powershell
$body = @{ model = 'minillm-cpu'; max_tokens = 80; temperature = 0
    messages = @(@{ role = 'user'; content = 'Once upon a time' }) } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$base/v1/chat/completions" -ContentType 'application/json' -Body $body
```

Ollama streams newline-delimited JSON by default. OpenAI returns JSON by
default and streams server-sent events with `stream: true`. Both support
temperature, seed, token limits and stop strings. Each generated token
is one character. Requests can generate up to 4,096 characters, while
each model step sees at most 128 characters. Chat prefixes messages with
role labels and treats the result as a continuation prompt. Client support
covers text generation and discovery. Features such as model management,
tools, embeddings and structured output are outside this subset.

### API tests and inference benchmark

Run the following command to start a temporary server through the Windows
launcher, exercise the HTTP endpoints and record throughput, first-character
latency and the server process's Windows working set.

```powershell
.\.venv\Scripts\python.exe test_server.py --benchmark artifacts/server-benchmark.json
```

On the i5-1335U with two threads, the median of three 192-character streaming
requests after warmup was 168 characters per second and 26 ms to first
character. The server used 205 MiB at idle and peaked at 218 MiB of
Windows working set. See the [server benchmark](artifacts/server-benchmark.json).

## More readable story continuations

The optional [3,500-step weights](artifacts/model-sentences.pt) continue the
original model for 1,000 additional CPU updates. They reached held-out loss
of 1.596 nats per character, compared with 1.678 at step 2,500.
The [extended loss log](artifacts/training-sentences.csv) includes both stages.

The optional sentence guide blends the Transformer's scores with character
sequence frequencies from the training split. It joins line wraps and
collapses runs of spaces before counting. This makes invented words less
common and can echo phrases from the novel. Passage-level coherence still
varies.

In 24 samples of 100 generated characters per configuration at temperature
0.8, the share of complete interior words found in the training vocabulary
was 71.2% for the original weights, 77.7% for the extended weights, and 98.9%
for the extended weights with the guide. This measures vocabulary overlap.

From Command Prompt in the project folder:

```cmd
MiniLLM-CPU.cmd generate "Alice opened the door and" --weights artifacts\model-sentences.pt --sentence-guide --temperature 0.75 --tokens 100 --seed 42
```

To try the same model in Ollama while keeping the original server available,
use a second port. Start the server in one Command Prompt.

```cmd
start_server.bat --port 11436 --weights artifacts\model-sentences.pt --sentence-guide
```

Run the client in another Command Prompt.

```cmd
set "OLLAMA_HOST=http://127.0.0.1:11436"
ollama run minillm-cpu "Alice opened the door and"
```
