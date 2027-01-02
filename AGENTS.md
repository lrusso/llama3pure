# AGENTS.md

Guide for anyone (human or AI agent) changing this repository: what each part does, how the parts fit together, and the rules every change must meet.

## What this repository is

llama3pure runs Llama 3 and Gemma 3 language models from GGUF files with no external code. It has three ways to run the same inference:

| Target      | File                      | How it runs                                       |
| :---------- | :------------------------ | :------------------------------------------------ |
| Desktop (C) | `llama3pure-c-engine.c`   | Command-line program built with `make llama3pure` |
| Node.js     | `llama3pure-js-engine.js` | Imported as a module and called as a function     |
| Web         | `llama3pure-js-engine.js` | The same file, started as a Web Worker by a page  |

Both engines only run Q8_0 models. The JavaScript engine is one file used both by Node.js and by the browser. In the browser the whole model runs in the GPU with WebGL when it can. The C engine is a separate implementation of the same pipeline.

## Files

| File                            | Purpose                                                            |
| :------------------------------ | :----------------------------------------------------------------- |
| `llama3pure-js-engine.js`       | JavaScript inference engine (Node.js and Web Worker)               |
| `llama3pure-c-engine.c`         | C inference engine, single source file                             |
| `Makefile`                      | Builds the C engine. `make llama3pure` is the build that matters   |
| `llama3pure-web-demo.htm`       | Web chat client. Loads the engine from `llama3pure-js-engine.js`   |
| `llama3pure-web-standalone.htm` | The same client with the engine embedded inside the page           |
| `llama3pure-nodejs-demo.js`     | Minimal Node.js example                                            |
| `tests.js`                      | Test runner (all models, or the timed test of the dev engine)      |
| `tests.txt`                     | Sample chat history in JSON, used by the C tests                   |
| `index.html`                    | Landing page of the project site                                   |
| `README.md`                     | User documentation: arguments, parameters, messages, tested models |
| `CLAUDE.md`                     | Only points to this file                                           |

GGUF model files are not part of the repository. `tests.js` lists the file names it looks for in the repository folder and skips the ones that are missing. All of them are Q8_0, the only format that the engines run.

## The inference pipeline (both engines)

Both engines do the same steps in the same order:

1. **Parse the GGUF file**: header, metadata (architecture, dimensions, tokenizer vocabulary) and the tensor table.
2. **Load the weights**: the large matrices stay quantized, exactly as they are in the file, and are read in place (with WebGL they are copied to textures, still quantized). Only small tensors (normalization weights) are turned into floats. Nothing is dequantized ahead of time, because that would multiply the memory used.
3. **Encode the chat**: the chat history is turned into tokens with the model's chat template. Llama uses header tokens and a tiktoken-style vocabulary; Gemma uses turn tokens and a SentencePiece-style vocabulary, with the system prompt merged into the first user message. The spaces and line breaks around every message are removed, as the templates do; the system prompt is trimmed only with Llama, because the Gemma template leaves it as it is. When the template of a Llama model has the date (3.1 and 3.2), the system message starts with the date up to which the model knows things and the date of today, even without a system prompt. An empty system message in the history is encoded as the templates do, and an empty system prompt argument is no system prompt. The text is split into words, and in every word the pair of neighbours whose token has the lowest id is joined until no pair is a token (the ids are in the order of the merges in both vocabularies). Taking the longest token instead gives other tokens than the ones the model was trained with, and misspelled replies. The words are the ones of llama.cpp: with Llama, contractions, letters, up to 3 digits, symbols and spaces (each engine has its own tables of the Unicode letters and digits); with Gemma, the text is cut at the spaces, and the runs of spaces, tabs or line breaks and some tags are whole tokens. Special tokens typed by the user are plain text.
4. **Prefill**: the prompt tokens go through the transformer in batches of up to 32 tokens (`PREFILL_BATCH_SIZE`). Each weight row is dequantized once into a small reusable buffer and applied to several tokens.
5. **Generate**: one token at a time. Each step runs the transformer for a single token with kernels that read the quantized weights directly, computes the logits over the vocabulary and samples the next token (top-k, top-p, min-p and then the temperature, in the order of llama.cpp). A top-k of 0 or less is no limit: the best 256 tokens are tried first, and the whole vocabulary is sorted only when top-p and min-p drop none of them. The sum of top-p then goes over all the logits in the order of their ids, to round like llama.cpp.
6. **Stop** on any token that ends a reply (the end of the sequence, of the turn, of the text or of the message, and `</s>` with Gemma, as llama.cpp does), when the token limit is reached, or when the output is stuck repeating itself.

Common details:

- **Supported weight formats**: both engines only run models with Q8_0 matrices and F32 normalization weights, and give an error with anything else.
- **KV cache**: the keys and values of attention are stored quantized to Q8_0, and the cache grows as the conversation gets longer instead of being reserved for the whole context. The JavaScript engine makes room for the whole prompt at once before the prefill, so no old copies are left behind while it reads. In JavaScript mode the cache is made of chunks of 256 positions that are never copied, and the ones that left the sliding window of Gemma are dropped (`trimKv`). With WebGL it is in two textures of half floats.
- **RoPE scaling**: the models trained for long contexts say in the file how to scale the positions, and without it the replies get worse. Llama 3.1 and 3.2 have a tensor, `rope_freqs.weight`, that divides every frequency. Gemma 3 4B has a factor (`rope.scaling.factor`) that divides the frequencies of the layers without a window. With WebGL the tensor arrives with the weights, in `gpuUploadNorm`.
- **Gemma specifics**: sliding-window attention on the local layers, extra normalization steps, GELU activation and soft-capping of the final logits. Llama uses SiLU.
- **Tokens to text**: a character can be cut in several tokens, so the text of the tokens is joined as bytes and read as UTF-8. The Gemma vocabulary has a token for every single byte (`<0x00>` to `<0xFF>`), used for the characters that have no token of their own. The JavaScript engine shows damaged bytes as U+FFFD and leaves out a character that is still cut when the reply ends (`utf8Size`, `decodeUTF8`); the C engine writes the bytes as they are. Gemma also has a token for two spaces in a row and often picks it after a period: it is part of the reply of the model, not an error of the engine. The special tokens that the model writes (`isSpecialToken`, `is_special_token`) are not shown, and neither are the line breaks at the end of a reply.
- **Context limit**: when the prompt does not fit in the context (or in the token limit), nothing is computed. The JavaScript engine reports it with a `complete` message whose `output` is `null`; the C engine prints a "Context length exceeded" line. The token limit counts the prompt and the reply.

## Same logic as llama.cpp

llama.cpp is the reference of both engines: the same file and the same chat must give the same prompt tokens, the same operations and the same order of sampling. When a reply looks wrong, compare with it first.

- At temperature 0, the replies of `node tests.js` are the same in the C engine, in the JavaScript engine and in llama.cpp with the 5 models tested (Gemma 3 270m, 1B and 4B, and Llama 3.2 1B and 3B).
- **Long replies can end up with other words.** It is rounding, not logic: here the KV cache has 8 bits (16 with WebGL), while llama.cpp keeps it in 16 bits and turns the inputs of the matrices into 8 bits on the CPU. With a KV cache in floats and the weights of llama.cpp turned into floats, the logits of Gemma 3 1B were the same (0.016 at most between them). With Gemma 3 4B, the average difference with llama.cpp on the GPU is 0.005 with WebGL, 0.065 in C and 0.074 in JavaScript mode, and llama.cpp on the CPU is at 0.13. The 8 bits are on purpose: 16 would nearly double the RAM of the cache.
- To compare, use greedy sampling (temperature 0), the chat already rendered with the template of the model and the same date (the Llama template has the date of today). Compare the tokens of the prompt first, then the logits and only then the text. Temperature 0 does not run top-k, top-p or min-p: after a change in the sampling, test it also with a higher temperature.
- **Differences on purpose:** there is a default system prompt; a reply that repeats itself is stopped; a system message goes to the start wherever it is in the history; a history that ends with a message of the model gets a new reply instead of a longer one; Gemma chats whose roles do not alternate are replied instead of refused; and the context size is used as given instead of rounded up to a multiple of 256.

## JavaScript engine (`llama3pure-js-engine.js`)

One file, no imports, written in ES5. Every character of the source, also in the comments, must be below U+0100 (write the others as `\uXXXX`): a single one above makes V8 keep the whole source with 2 bytes per character, about 160 KB more of heap. It is organized in sections, in this order: constants, UTF-8 decoding, state, DataView helpers, FP16 conversion, Q8_0 KV cache, matrix kernels (prefill and single-token), math functions, GGUF parsing, model loading, transformer forward pass, sampling, tokenizer, chat templates, WebGL inference (context and passes, shaders of WebGL 2, shaders of WebGL 1, copy of the model to textures, forward pass), generation and the message handler.

**Entry point.** The function `llama3pure(data)` receives a message object:

- `{ type: "load", model: ArrayBuffer, ... }` parses the file and prepares the model. In a Worker, instead of `model`, it can have `file` (a `File`, read in pieces with `FileReaderSync`) or `isRemote: true` with `size` (the page gives the pieces, see below). Optional fields: `cbRender`, `systemPrompt`, `maxTokens`, `contextSize`, `temperature`, `topP`, `minP`, `topK`. The options that are not given get their defaults in every load.
- `{ type: "piece", buffer: ArrayBuffer }` is the answer of the page to a `read` message; `buffer` is `null` when the download failed.
- `{ type: "generate", chatHistory: [...] }` encodes the chat and produces a reply.
- `{ type: "stop" }` ends the reply after the token being written. The answer is the `complete` of that reply, with the text written so far.

The same function serves both environments:

- In **Node.js** the file is imported (`module.exports`) and called directly. Tokens arrive through the `cbRender` callback.
- In a **Web Worker** the file sets `self.onmessage` and answers with `postMessage`: `progress` (`loaded` and `total` bytes, when it knows them), `read` (`at` and `length` of the piece of a download that it needs), `loaded`, `error` (`read` or `model`: the load failed), `token` and `complete`.

In a Worker the reply is written one token per message (`writeReply`): after each one, the engine asks itself for the next with a `step` message (`stepPort`). With a loop, as in Node.js, a `stop` would not be read until the reply ends. So the client has to wait for `complete` before it sends another `generate`.

The engine has no user-facing text. Error situations are reported as data (for example `output: null` with `promptTokens` and `tokenLimit`), and the client decides what to show.

**Memory.** In JavaScript mode the model `ArrayBuffer` is the only large block: the weights are read through typed-array views over it. With WebGL the file is never whole in RAM: it is read forward only, in pieces of 8 MB (a file) or 16 MB (a download), every piece goes to the textures, and only the header of the file stays. Everything else is small and allocated on first use: the vocabulary tables, the prefill buffers (released when the prefill ends), the logits and the generation scratch, and the KV cache (grown on demand). The scratch is written over the metadata of the file that the engine does not use (`idleOffset`, `idleBytes`), so the engine writes in the buffer it receives; `parseGGUF` leaves it so that it can be parsed again.

**Load.** `loadSource` runs the load in steps: the header, the textures and, when WebGL can't be used, the whole file for the JavaScript mode. A step stops when it needs bytes that are not in memory (`sourceHas`) and goes on when they arrive (`continueLoad`). The pages read the picked files and do the downloads because the Worker of a `data:` URL has no origin: Safari does not let it read files and the servers refuse its requests. Do not use synchronous requests: Chrome keeps the bytes of all of them in RAM. The positions in the file are plain numbers, never 32-bit integers, so files of more than 2 GB can be opened with WebGL; the JavaScript mode needs the whole file in one `ArrayBuffer`, whose size limit depends on the browser.

**Kernels of the JavaScript mode.** Almost all the time of a run is spent in the matrix kernels, so they are written for the JIT compilers of the browsers:

- Prefill (`matmulBatch`): every row is dequantized into a small Float64 buffer, and a tile kernel (`deqTile`) multiplies 4 rows by 3 tokens per pass.
- Single token (`matmul`): a fused kernel reads the quantized weights as 32-bit words and processes 6 rows per pass.

**WebGL.** In a Web Worker, `gpuStep` tries WebGL 2 and then WebGL 1 (`gpuContext` checks that it can draw floats and that the model fits in its textures). If both fail, `gpu` stays `null` and everything runs in JavaScript. With WebGL the whole forward pass (`gpuForward`: embedding, attention, KV cache, FFN and logits) runs in fragment shaders, and only the tokenizer and the sampling run in JavaScript. What to know before changing it:

- The weights are in integer textures in WebGL 2 and in RGBA bytes (plus 128) in WebGL 1, with the scales of the blocks in a half-float texture. The vectors are float textures, 4 values per texel. WebGL 1 has no instances, no several outputs and no integer operators, so it has its own shaders (`gpuCreatePrograms1`): a change in a shader goes into both. Do not use `mix` with very large numbers: some drivers compute it as `x + (y - x) * a`, which loses `y`. The attention mask of WebGL 1 picks every value with `?:` for that reason. `ftanh` must be the same approximation as `fastTanh`, with the same limit (4.97).
- `gl.finish()` does not wait in Chrome: only `readPixels` does (`gpuWait`). The upload waits every 2 MB, because with more bytes on the way the browser grows its transfer buffers and never shrinks them. The batches of the prefill wait every 4 layers (`GPU_BATCH_LAYERS`), because a long queue freezes the page and the videos.
- The vocabulary matrix is cut in textures of up to 32 MB. `gpuSettle` reads a texel of every new WebGL 1 texture, because Chrome keeps a second copy until it is read. `invalidateFramebuffer` makes Safari much slower: do not use it.
- When the browser takes the WebGL context away, or its GPU process dies, the model is loaded again and the reply goes on after the tokens it already had (`unfinished`), once per reply. That needs a file or a download: a buffer is gone after the load, and the reply ends there. `isContextLost()` can still say no inside the same message, so `gpuForward` writes a `NaN` in the logits before `readPixels`: if it stays, nothing was read. When there is no GPU memory for a longer KV cache (`gpuEnsureCapacity`), that reply fails and the cache is left empty for the next one; a growth can also fail because the GPU process died, so the same `NaN` check is made there with one pixel. In JavaScript mode, `ensureKvCapacity` makes the chunks last, so what is ready when the memory runs out can still be used.
- The replies can differ from the ones of the JavaScript mode in some words, because the KV cache has 16 bits here and 8 bits there.
- In Chrome it uses more RAM than the JavaScript mode while it replies (with Gemma 3 1B, about 65 MB more in WebGL 2 and 90 MB in WebGL 1). Most of it is what macOS and Chrome take for any drawing, and it is released a few seconds later.
- `node tests.js perf` runs in Node.js, so it does not measure WebGL: test it in a browser, with WebGL 2 and also with WebGL 1.

**Between calls.** The KV cache is kept after a reply. On the next `generate`, the positions whose tokens match the start of the new prompt are reused, so a chat does not recompute its whole history every turn.

## C engine (`llama3pure-c-engine.c`)

One source file that only needs the C standard library and the math library. Build it with:

```bash
make llama3pure
```

That runs `gcc -O3 -o llama3pure llama3pure-c-engine.c -lm`. On Windows the README shows the `cl` command. The other Makefile targets are optional variants.

**How it runs.** Each execution is one reply: the program reads its arguments, maps the model file into memory, encodes the prompt (`-prompt`) or the JSON chat history (`-chathistory`), runs the prefill, generates the reply to standard output and exits. Nothing is kept between executions, so there is no KV cache reuse between turns. The arguments are listed in `README.md`.

**Structure.** The file follows the same order as the pipeline: GGUF definitions, model structures and memory management, FP16 table, Q8_0 dequantizer, Q8_0 KV cache, matrix kernels, GGUF parsing, weight loading, the transformer blocks, the tokenizer, the chat template and chat-history parsing, and `main`. The chat history is read by a small JSON parser of its own (`parse_chat_history`), which gives an error with a broken file.

**Kernels.** The matrix kernels are written in portable C so the compiler can vectorize them: rows are dequantized in interleaved groups and multiplied by several tokens at once in the prefill, and the last prompt token is computed inside the last prefill batch. No compiler-specific intrinsics headers are used.

**Memory.** The model file is mapped, not copied. The KV cache and the RoPE tables are reserved for the whole context, but only the pages that are written take RAM. `release_pages` gives back to the system the whole pages that will not be read again, by mapping untouched ones over them, so the block they belong to stays valid. It is used every 64 positions (`RELEASE_INTERVAL`) for the RoPE rows of the past positions and, in the local layers of Gemma, for the keys and values that left the sliding window (`release_past`); after the prefill, for the part of the scratch block that the logits do not use; and once the prompt is tokenized, for the vocabulary offsets, of which one of every 32 is kept (`VOCAB_STRIDE`, read by `generated_token`). Position `n` of the cache is always in the same place: the kernels do not know that older pages were released. On Windows `release_pages` does nothing.

After any change to this file, rebuild with `make llama3pure` and test with that binary.

## Web client (`llama3pure-web-demo.htm`)

A single-page chat application in one file, with its styles and script inside, written in ES5.

- It creates a Web Worker from `llama3pure-js-engine.js`, so it must be served by a web server next to that file.
- The model is chosen from disk (read in pieces with `FileReader`, in `readPiece`) or downloaded from a URL in pieces with `XMLHttpRequest` range requests (`downloadPiece`): the worker asks for every piece and the page transfers it, so the model is never whole in the memory of the page. When the server does not give the size or ignores the ranges, the file is downloaded whole and its `ArrayBuffer` is transferred to the worker.
- It keeps the chat history, sends it whole with every `generate` message and renders the reply while the `token` messages arrive (Markdown to HTML, code blocks with a copy button). Several spaces between two words are shown as one, except in the code and in the indentation of the lines; the history keeps the reply as the model wrote it.
- A reply can be regenerated, alternative replies can be browsed, and the last prompt can be edited. While a reply is written, the send button is a square that stops it.
- The settings (gear icon) hold the theme and the context size (2048 tokens by default), which can be changed until a model is loaded. The temperature is 0.8 and a reply has no other limit than the context.
- The interface texts are in English and Spanish, chosen from the browser language. Messages for situations reported by the engine (such as a prompt that exceeds the context or a model that can't be loaded) are written here, not in the engine.

## Web standalone client (`llama3pure-web-standalone.htm`)

The same page as the web client with one difference: the Worker is created from a `data:text/javascript;base64,...` URL that contains the whole JavaScript engine. It can be opened as a local file, without a web server.

Two things must always hold:

- Apart from the line that creates the Worker, both `.htm` files are identical. A change to the client goes into both.
- The embedded engine is byte for byte the content of `llama3pure-js-engine.js`. After every change to the engine, encode the file again in base64 and replace the embedded text, then check that decoding it gives the same bytes as the file.

## Testing

```bash
node tests.js        # every model found in the folder, with the C engine and with Node.js
node tests.js perf   # 5 timed rounds of every model with the engine and 5 with the dev engine, alternated, and a report
```

`node tests.js` sends the chat of `tests.txt` to every model, first with the C engine (the binary has to be built before) and then with the JavaScript engine, at temperature 0 and with a context of 2048 tokens. Both engines must give the same reply. Node.js has no WebGL, so this only tests the JavaScript mode: after a change in the WebGL code, open the web client in a browser and try it with WebGL 2 and with WebGL 1.

`node tests.js perf` compares `llama3pure-js-engine-dev.js` (the engine with a possible improvement, placed next to the engine) with `llama3pure-js-engine.js`. It runs every model found in the folder, one process at a time: 5 rounds with `llama3pure-js-engine.js` and 5 rounds with `llama3pure-js-engine-dev.js`, alternated (engine, dev engine, engine, dev engine and so on) so the order of the runs does not favor either of them. If the dev engine is missing it says so and measures nothing. In every round it holds a chat of two turns with each one (the two questions of the normal tests, with the reply to the first one sent back in the history of the second), and measures, for every model, the columns of the report below, followed by the columns of the second turn and by the two replies: the process memory at the start, after reading, after loading, after generating and at its peak, and the time to load, to prefill, to the first token, per token and in total. The prefill time is the time to the first token minus the average time per token. It also measures two exact counters after the load and after each turn, each one read after a forced garbage collection so that only the memory still in use is counted: the JavaScript heap (`RAM heap ...`, also measured at the start) and the bytes of the buffers of the engine without the model file (`RAM buffers ...`). The memory of the process is always read before the collection, and the time of the collections is not counted in the total. After the 10 rounds it makes one more run of every model with each engine to find the exact peaks (`RAM heap peak` and `RAM buffers peak`): that run forces a collection on every token, so its times are not used, and one run per engine is enough because the counters are exact. The peaks are measured from the first token on: what the prefill uses and releases before it is not in them. Model file names can be given after `perf` to run only those. It runs at temperature 0, so the same engine gives the same replies in every run and two versions of the engine can be compared column by column; a reply that changes means the output of the engine changed. Nothing is saved to a file: when the 10 rounds are over it prints one report of the dev engine with respect to the engine: for every model, the instances where the dev engine is faster, slower or equal and where it uses less, more or the same RAM, with the percentage of difference between the averages of the 5 rounds, and whether the replies are identical. Next to every percentage it says whether the rounds of both engines overlap: `(no overlap)` means that every round of one engine is on the same side of every round of the other one, so the difference is firm in that execution; `(overlap)` means that the rounds are mixed. The last line counts the instances without overlap. The two exact peaks are marked `(one run per engine)` instead, because they have no rounds to compare.

## Rules for every improvement or fix

A change that breaks one of these rules is not acceptable, whatever else it improves. There is only one exception, for rules 1 and 2: a change that makes the engines do what llama.cpp does may use a bit more RAM or be a bit slower. Its cost is always reported with numbers. Rules 3 and 4 have no exceptions.

1. **It must not use more RAM at any point.** Memory is compared at every stage of the process (start, after reading the model, after loading, during and after each reply, and the peak), on every model and in every engine the change touches. A higher number at any single point breaks the rule, even when other points go down.
2. **The inference process must not be slower at any point.** Every stage counts: loading, tokenizing, prefill, first token, time per token, each turn of a chat and the total. A stage that gets slower breaks the rule, even when another stage gets faster.
3. **No libraries or dependencies.** No packages, no imports of external code, no WebAssembly, no scripts from a CDN, no build tools, no third-party C libraries or intrinsics headers. Everything the engines and the clients need is written by hand in this repository.
4. **The JavaScript engine must be pure ES5.** Use `var`, function declarations and expressions, and typed arrays. Do not use `let`, `const`, arrow functions, classes, template literals, destructuring, spread, `Promise`, `async`/`await`, `for...of`, `Map`, `Set` or any other feature added in ES2015 or later. The same applies to the script inside the two `.htm` files.

How to work within the rules:

- Measure with `node tests.js perf`. It is the tool for every measurement of the JavaScript engine: do not write another benchmark, harness or script for it. If a measurement is missing from it, add it to `tests.js`.
- Measure the original code and the changed code with real models, as described in the next section. Do not estimate.
- Run measurements one process at a time: `node tests.js perf` repeats every model 5 times with each engine before a number is said to go up or down.
- Check that the output did not change unless changing it is the purpose of the fix.
- When a change cannot meet a rule, do not present it as finished: report the numbers and where the rule is broken.
- Keep the two engines consistent when a change applies to both, rebuild the C binary after changing the C engine, and update the engine embedded in the standalone page after changing the JavaScript engine.

## Comparing a possible improvement with the original code

A possible improvement is always judged against the original code of the project, and the comparison is always made by `node tests.js perf`, which measures both engines and prints the report of the comparison.

- **The original code** is `llama3pure-js-engine.js`, as it is in the last commit. **The changed code** is `llama3pure-js-engine-dev.js`: a copy of the engine, in the same folder, with the possible improvement applied.
- **Everything is done in the repository folder.** It has all that is needed to work: the two engines, `tests.js` and the model files. Do not create temporary folders, copies of the repository or copies of the last commit anywhere else to measure or to compare.
- **The new logic is created in `llama3pure-js-engine-dev.js` first.** `llama3pure-js-engine.js` is not modified while the improvement is being judged. The dev engine is a working file, ignored by git: it is never added to the repository.
- One execution of `node tests.js perf` is the whole comparison: it runs 5 rounds of every model with `llama3pure-js-engine.js` and 5 rounds with `llama3pure-js-engine-dev.js`, alternating one round of each and one process at a time, so both are measured with the same `tests.js`, the same model files, the same machine and the same session. Results from an earlier execution are not reused.
- These steps are the whole procedure: follow them directly. Do not read or inspect `tests.js` before measuring. It looks for the two engines and the model files in its own folder and prints the report at the end, and nothing else about it is needed to run the comparison. Read `tests.js` only when the task is to change it.
- The measurements are kept in memory, 5 rounds per engine and one object per model in every round, and nothing is saved to a file. The report printed at the end is made from them, model by model and key by key:
  - Each `RAM ...` and `Speed ...` key is one instance. Its value for an engine is the average of the 5 rounds of that engine. The dev engine reaches the expected result at that instance when its value is the same as the value of the engine, or lower. The report lists every instance as faster, slower or equal (less, more or the same RAM), with the percentage of difference.
  - `Reply` and `Reply turn 2` must be identical in the engine and in the dev engine, unless changing the output is the purpose of the fix.
  - An object with an `Error` key, or a model that is missing from a round, is a failed measurement: its instances count as not measured.
- The cells of the report table come from this comparison and from nothing else.
- **Only when the improvement is valid, it is implemented from `llama3pure-js-engine-dev.js` into `llama3pure-js-engine.js`**, and the engine embedded in the standalone page is updated. An improvement that is not valid stays out of `llama3pure-js-engine.js`.

## Limit on testing rounds

A testing round is the set of runs an AI agent makes to check one possible improvement: one execution of `node tests.js perf`, which runs every model 5 times with the engine and 5 times with the dev engine.

- **Exactly 5 runs per model and per engine in every round. Always 5: never fewer, never more.** That is what one execution of `node tests.js perf` does, so one possible improvement gets one execution, and then the round is over.
- If the result is not good enough after that execution, the agent does not run the same thing again. It tries something else (a different change or a different approach), and that new attempt gets its own round, and so on.
- When the report shows more RAM or a slower result at any instance, the agent keeps trying with other logic directly. It does not ask the user whether to continue and it does not stop to wait for an answer: it goes straight to the next attempt.
- The number applies to every model separately and to every round. It is not a total for the whole session.

## Report required at the end of every improvement

When an AI agent finishes a possible improvement, it must end its work with a results table. The table is mandatory, whether the improvement worked or not. Its cells are decided by the comparison of the engine with the dev engine made by `node tests.js perf`, as described in "Comparing a possible improvement with the original code".

- **One row per GGUF model that was tested.** Every model used in the tests appears, with its file name. Models that were not tested are not listed as if they had been.
- **One single table, with one column per instance of the process.**
- **The columns are mandatory.** Every table has these ten columns, in this order, and none of them may be left out: `RAM start`, `RAM after read`, `RAM after load`, `RAM after generate`, `RAM peak`, `Speed load`, `Speed prefill`, `Speed first token`, `Speed time per token` and `Speed total`. So every one of those instances must be measured in every round. When a chat of several turns is tested, one extra column per turn is added (for example `Speed first token turn 2`); extra columns never replace the mandatory ones.
- **No numbers in the cells.** Each cell holds only one of two emojis:
  - ✅ the expected result was reached at that instance.
  - ❌ it was not.
- **What ✅ means in a RAM cell:** at that instance the new code uses the same RAM as before, or less.
- **What ✅ means in a speed cell:** at that instance the new code is as fast as before, or faster.
- Any other outcome is ❌: more RAM at that instance, or slower at that instance. A mandatory instance that was not measured is marked ❌; it is never marked ✅ and its column is never removed.

Example of the layout (the cell values are illustrative, the columns are mandatory):

| Model                           | RAM start | RAM after read | RAM after load | RAM after generate | RAM peak | Speed load | Speed prefill | Speed first token | Speed time per token | Speed total |
| :------------------------------ | :-------: | :------------: | :------------: | :----------------: | :------: | :--------: | :-----------: | :---------------: | :------------------: | :---------: |
| gemma-3-1b-it-Q8_0.gguf         |    ✅     |       ✅       |       ✅       |         ✅         |    ✅    |     ✅     |      ✅       |        ✅         |          ✅          |     ✅      |
| Llama-3.2-1B-Instruct-Q8_0.gguf |    ✅     |       ✅       |       ✅       |         ❌         |    ❌    |     ✅     |      ✅       |        ✅         |          ✅          |     ✅      |

A single ❌ anywhere in the table means the improvement breaks the rules above and must not be presented as valid, unless it is the exception for llama.cpp of those rules.
