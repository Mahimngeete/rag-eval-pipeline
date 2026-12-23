# Module 8: LLM integration

## Learn it

### 8.A Inference and providers

**Inference** is using a trained model, as opposed to training it. We don't host LLMs. We send HTTPS
requests to **Groq** (a company that serves open models on its own fast chips) and **Google Gemini**.

**Don't confuse** Groq, the inference company, with Grok, the model from xAI.

### 8.B One interface, two providers

```python
class LLMProvider(ABC):
    @abstractmethod
    def generate(self, messages, *, temperature=0.0, max_tokens=None, json_mode=False) -> LLMResponse:
        """Return a completion. Must raise (never return empty text) on provider failure."""
```

**Analogy.** A wall socket. The pipeline plugs in and doesn't care which power station is behind it.

`GroqLLM` and `GeminiLLM` in `generation/providers.py` translate the differences. For example, Gemini
wants the system prompt in a separate field and calls the assistant role "model".

### 8.C The three message roles

- **system:** the rules. Ours is `ANSWER_SYSTEM`.
- **user:** the sources and the question.
- **assistant:** earlier answers, for follow-ups.

### 8.D Important settings

| Setting | Ours | Effect |
|---|---|---|
| `temperature` | 0.0 | Consistent output |
| `max_tokens` | 1024 | Upper limit for the reply, not a target |
| `json_mode` | on | Asks the provider for valid JSON |
| `reasoning_effort` | low (GPT-OSS) | Hidden reasoning uses up `max_tokens` too |

### 8.E When the provider fails

**Exponential backoff** means waiting longer after each failure: about 1, 2, 4, then 8 seconds.
**Jitter** adds a little randomness, so that many clients don't all retry at the same instant.

```python
delay = min(self.base_delay_s * (2 ** (attempt - 1)), self.max_delay_s)
spread = delay * self.jitter
return max(0.0, delay + random.uniform(-spread, spread))
```

Only temporary problems are retried (408, 409, 429, 5xx, timeouts). A wrong key (401) or unknown model
(404) fails at once, because waiting can't fix it.

**Misconception:** "Retry everything to be safe." Retrying a permanent error only wastes time and quota.

---

## Question bank

### 8.1 Why Groq?
- **Say:** "It gives fast hosted access to open-weight models through a simple API, so I don't need a GPU. My code isn't tied to it, because it sits behind an interface."
- **Detail:** The default is `openai/gpt-oss-120b`. *DEVELOPMENT.md records Groq as an agreed preference, without a benchmark behind it.*
- **Example:** Switching to Gemini is one selection in the Playground.
- **Follow-up:** *"What is the risk?"* Limits, changing models and sending document text to a third party. Model removal really happened to this project.

### 8.2 What did you do when a model was withdrawn?
- **Say:** "Groq no longer offered `llama-3.3-70b-versatile` and calls failed with `model_not_found`. The models are listed in a YAML file, so I updated the catalog. I also had to handle differences in the new models."
- **Detail:** Commit `a9dcee5`. The new reasoning models used tokens on hidden reasoning and sometimes wrote citations as `【1】`. Both needed code changes.
- **Example:** The model check allowed 16 tokens. A reasoning model used all 16 before answering, so the reply was empty. The limit became 256.
- **Follow-up:** *"Why not switch automatically to another model?"* In a benchmark that would silently change what is being measured. A clear error is better.

### 8.3 How do you protect API keys?
- **Say:** "They stay on the server in `.env`, which Git ignores. In code they are `SecretStr`, so they don't print, and any key found in logs or errors is redacted."
- **Detail:** `core/secrets.py` replaces registered values and known key patterns. The health endpoint says only whether a key is set.
- **Example:** The browser never sees a key: it calls my backend, and the backend calls Groq.
- **Follow-up:** *"Any mistakes?"* Yes. The project log records that real keys were once placed in `.env.example`. The commit was rewritten and key rotation was advised. The lesson: templates must stay blank, and a leaked key must be replaced, not only deleted.

### 8.4 What is a system prompt?
- **Say:** "The message that sets the model's role and rules. Mine says to use only the sources, cite them, admit missing evidence and return JSON."
- **Detail:** Models are trained to give it priority, but that isn't a security boundary.
- **Example:** Retrieved text goes in the *user* message, clearly marked as untrusted.
- **Follow-up:** *"Can a user override it?"* They may try. So the important checks, such as citations, are in code.

### 8.5 How do you get structured output from an LLM?
- **Say:** "I ask for JSON in the prompt, switch on the provider's JSON mode, then parse and validate it myself."
- **Detail:** Groq uses `response_format={"type": "json_object"}`, and Gemini uses `response_mime_type`. JSON mode gives valid JSON, not necessarily the right fields.
- **Example:** `parse_answer()` also copes with JSON inside a code fence.
- **Follow-up:** *"Is there something stronger?"* Schema-constrained output, where the provider enforces the fields. I don't use it yet.

### 8.6 What is `max_tokens`, and what happens when it's reached?
- **Say:** "It limits the length of the reply. When it's reached, the output is cut off, which can break the JSON. I record it as truncated."
- **Detail:** `truncated = response.finish_reason in ("length", "MAX_TOKENS")`.
- **Example:** With reasoning models, hidden reasoning counts too, so 1,024 may leave less for the answer than expected.
- **Follow-up:** *"What would the user see?"* If the JSON is broken, the raw text is still checked for citations, and it is withheld if none are valid. The trace shows the format error.

### 8.7 Do you stream responses?
- **Say:** "No. The request waits for the full answer. I need the complete JSON to check citations before showing anything."
- **Detail:** Streaming would show text that might later be withheld.
- **Example:** The UI shows a busy state. The timeout for LLM calls is 180 seconds.
- **Follow-up:** *"How could you stream safely?"* Stream progress stages first ("searching", "reading 5 sources"), or stream the text marked as unverified and confirm at the end.

### 8.8 How do you deal with rate limits?
- **Say:** "Two layers. A client-side limiter keeps under the allowed requests per minute, and if a 429 still comes, I wait as long as the provider asks."
- **Detail:** `RateLimiter` is a sliding window, set to 30 a minute for Groq and 15 for Gemini. Waits up to 120 seconds are respected. A used-up daily quota fails immediately.
- **Example:** "Please try again in 7.66s" is read from the error message itself.
- **Follow-up:** *"Is the limiter shared between servers?"* No, it's in memory for one process. Several servers would need something like Redis.

### 8.9 Which errors do you retry?
- **Say:** "Only temporary ones: timeouts, connection errors, 408, 409, 429 and server errors. Up to five attempts, with growing delays."
- **Detail:** SDK retries are turned off for Groq (`max_retries=0`), so retries don't multiply.
- **Example:** 401 becomes `provider_auth_error` at once, with the hint "check the API key".
- **Follow-up:** *"Can the user wait too long?"* Yes. The backend may continue after the browser's 180-second timeout. DEVELOPMENT.md lists that.

### 8.10 How would you choose a model?
- **Say:** "By measuring quality on my own questions, then cost, speed, context size, privacy and whether it follows my format."
- **Detail:** For my prompt, following the citation format matters as much as intelligence.
- **Example:** According to the project log, gpt-oss-20b often left out citations, so its answers were withheld, while gpt-oss-120b and Qwen cited properly.
- **Follow-up:** *"Is bigger always better?"* No. For short extraction from good sources, a smaller model may be equal and cheaper.

### 8.11 How do you track cost?
- **Say:** "I store input and output tokens for every call. Cost is tokens times price, but my price file is empty, so the app shows 'n/a' and doesn't guess."
- **Detail:** If a provider reports no usage, the value is `None`, not 0. Judge tokens are stored separately.
- **Example:** 3,000 input tokens at an *example* price of $0.15 per million cost $0.00045.
- **Follow-up:** *"What is the biggest part?"* Usually input, because of the retrieved context. In evaluation it's the judge, which makes several calls per question.

### 8.12 What is prompt templating and versioning?
- **Say:** "A template has fixed text with places for the sources and question. A version id is saved with each result, so I know which wording produced it."
- **Detail:** `ANSWER_USER.format(sources=..., question=...)` with `PROMPT_VERSION = "grounded_answer_v1"`.
- **Example:** If I improve rule 2, it becomes v2, and v1 and v2 can be compared.
- **Follow-up:** *"Is the version updated automatically?"* No, a developer must change it. A hash of the text would be safer.

### 8.13 Have you verified the LLM integration live?
- **Say:** "Partly. GPT-OSS 120B on Groq works: my database has four real answers, two grounded with page citations and two refusals. Gemini generation, my default judge, has no recorded success, so I treat it as unproven."
- **Detail:** The clients are tested with real SDK error types and fake responses. The app distinguishes "configured", "reachable" and "verified".
- **Example:** Listing a provider's models proves the key works, not that a given model answers.
- **Follow-up:** *"What would you do before a demo?"* Press Verify for the chosen model, then ask one known question.
