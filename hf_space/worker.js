import {
  AutoModel,
  AutoTokenizer,
  env,
  softmax,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0";

const MODEL_ID = "nishegde/ratio-filter-qwen3-1.7b-onnx";
const MAX_SEQUENCE_LENGTH = 1024;
const FIXED_SPECIALS = [
  "<|im_start|>",
  "<|im_end|>",
  "<|endoftext|>",
  "<|system|>",
  "<|user|>",
  "<|assistant|>",
  "[INST]",
  "[/INST]",
  "<s>",
  "</s>",
];

env.allowLocalModels = false;
env.useBrowserCache = true;

let tokenizer = null;
let model = null;
let loadPromise = null;
let specialTokens = FIXED_SPECIALS;

function send(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

function progressCallback(progress) {
  send("progress", {
    status: progress.status,
    file: progress.file || "",
    progress: Number.isFinite(progress.progress) ? progress.progress : null,
    loaded: progress.loaded || 0,
    total: progress.total || 0,
  });
}

async function loadModel() {
  if (model && tokenizer) return;
  if (!loadPromise) {
    loadPromise = (async () => {
      send("status", { message: "Loading tokenizer…" });
      tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, {
        progress_callback: progressCallback,
      });

      const discovered = Array.isArray(tokenizer.all_special_tokens)
        ? tokenizer.all_special_tokens
        : [];
      specialTokens = [...new Set([...FIXED_SPECIALS, ...discovered])]
        .filter(Boolean)
        .sort((a, b) => b.length - a.length);

      send("status", { message: "Loading 4-bit Qwen3 classifier into WebGPU…" });
      model = await AutoModel.from_pretrained(MODEL_ID, {
        device: "webgpu",
        dtype: "q4",
        progress_callback: progressCallback,
      });
      send("ready", { modelId: MODEL_ID });
    })().catch((error) => {
      loadPromise = null;
      tokenizer = null;
      model = null;
      throw error;
    });
  }
  await loadPromise;
}

function sanitize(text) {
  let output = text;
  for (const token of specialTokens) {
    if (output.includes(token)) {
      const neutralized = token.replace(/[<>|]/g, "�");
      output = output.split(token).join(neutralized);
    }
  }
  return output;
}

async function classify(text, threshold) {
  await loadModel();
  const inputs = tokenizer(sanitize(text), {
    truncation: true,
    max_length: MAX_SEQUENCE_LENGTH,
  });
  const outputs = await model(inputs);
  if (!outputs.logits?.data || outputs.logits.data.length !== 2) {
    throw new Error("The browser model did not return the expected two-label logits.");
  }
  const probabilities = Array.from(softmax(outputs.logits.data));
  const pAccept = probabilities[0];
  const pReject = probabilities[1];
  send("result", {
    verdict: pReject >= threshold ? "REJECT" : "ACCEPT",
    pAccept,
    pReject,
    tokenCount: inputs.input_ids?.dims?.at(-1) ?? null,
    threshold,
  });
}

self.addEventListener("message", async ({ data }) => {
  try {
    if (data.type === "load") {
      await loadModel();
      return;
    }
    if (data.type === "classify") {
      send("status", { message: "Running local WebGPU inference…" });
      await classify(data.text, Number(data.threshold));
    }
  } catch (error) {
    send("error", { message: error?.message || String(error) });
  }
});
