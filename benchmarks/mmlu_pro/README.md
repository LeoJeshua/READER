# MMLU-Pro API evaluation

This directory is independent of the earlier Transformers and embedded-vLLM
evaluators. It follows the OpenAI-compatible branch in the official
`TIGER-AI-Lab/MMLU-Pro` `evaluate_from_api.py`.

MMLU-Pro is not redistributed with this repository. Save the `validation` and
`test` splits of the official `TIGER-Lab/MMLU-Pro` release as JSON lists in
`data/mmlu_pro/validation.json` and `data/mmlu_pro/test.json`; Git ignores that
directory. Local response files are written to the selected `--output-dir`; use
`private/outputs/benchmarks/mmlu_pro/` to keep generated artifacts local.

Install API dependencies with `pip install -e ".[benchmarks]"`.
The launcher uses the active `python`, or the `PYTHON` environment variable.

## Official evaluation settings

- All validation examples from the matching category (5-shot in the official
  dataset)
- One user message through `/v1/chat/completions`
- `temperature=0`
- `max_tokens=4000`
- `top_p=1`
- `frequency_penalty=0`
- `presence_penalty=0`
- No stop sequence
- No input-token limit or prompt truncation
- Unparsed answers are randomly scored with the official seed `12345`

Concurrency, timeout, and retry settings only control API transport.
Environment HTTP proxies are ignored by default so local serving endpoints
work directly. Add `--use-env-proxy` when calling an external API that needs
the configured proxy.

## Run

The shared configuration sets benchmark and transport options; command-line
arguments override it. Supply your endpoint and served model explicitly:

```bash
bash benchmarks/mmlu_pro/run.sh --config configs/benchmarks/mmlu-pro.yaml \
  --base-url http://SERVER_IP:8000/v1 --model-name MODEL \
  --output-dir private/outputs/benchmarks/mmlu_pro/MODEL
```


```bash
bash benchmarks/mmlu_pro/run.sh \
  --base-url http://SERVER_IP:8000/v1 \
  --model-name ministral-3-8b-instruct-2512 \
  --output-dir private/outputs/benchmarks/mmlu_pro/ministral3_8b_instruct
```

Small smoke test:

```bash
bash benchmarks/mmlu_pro/run.sh \
  --base-url http://SERVER_IP:8000/v1 \
  --model-name ministral-3-8b-instruct-2512 \
  --output-dir private/outputs/benchmarks/mmlu_pro/ministral3_8b_instruct_smoke \
  --assigned-subjects math \
  --max-per-subject 2
```

The evaluator resumes successful responses from existing per-category result
files unless `--overwrite` is supplied. Records left by failed API requests
are retried automatically. API usage fields are recorded when the server
returns them.
