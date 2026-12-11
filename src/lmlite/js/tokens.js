// Softmax over one step's final logits: the probability of any token and the n most probable [id, prob].
function tokenDistribution(logits, n) {
  let max = -Infinity;
  for (const x of logits) {
    if (x > max) {
      max = x;
    }
  }
  let sum = 0;
  const top = [];  // [id, logit], descending
  for (let id = 0; id < logits.length; id++) {
    const x = logits[id];
    sum += Math.exp(x - max);
    if (top.length < n || x > top.at(-1)[1]) {
      let i = top.length;
      while (i > 0 && top[i - 1][1] < x) {
        i--;
      }
      top.splice(i, 0, [id, x]);
      if (top.length > n) {
        top.pop();
      }
    }
  }
  const prob = (x) => Math.exp(x - max) / sum;
  return { prob: (id) => prob(logits[id]), top: top.map(([id, x]) => [id, prob(x)]) };
}

// generate() options that report each chosen token with its probability and the most probable
// other tokens. Transformers.js calls a custom logits processor last, right before it picks a
// token, then passes the pick to the streamer; probabilities are what the picker saw.
function tokenRecorder(tokenizer, alternatives, onRecord) {
  let step = null;
  let prompt = true;
  const ids = [];
  let decoded = '';
  return {
    logits_processor: [(inputIds, logits) => {
      step = tokenDistribution(logits.data, alternatives + 1);  // batch of one
      return logits;
    }],
    streamer: {
      put(value) {
        if (prompt) {
          prompt = false;
          return;
        }
        const id = Number(value[0][0]);
        ids.push(id);
        // Decode the whole answer so multi-byte characters split across tokens come out whole.
        const full = tokenizer.decode(ids, { skip_special_tokens: true });
        const complete = !full.endsWith('\uFFFD');
        const text = complete ? full.slice(decoded.length) : '';
        if (complete) {
          decoded = full;
        }
        if (!text && !tokenizer.decode([id], { skip_special_tokens: true })) {
          return;  // special tokens such as end-of-turn
        }
        onRecord({
          text,
          prob: step.prob(id),
          alternatives: step.top.filter(([other]) => other !== id).slice(0, alternatives)
            .map(([other, prob]) => ({ text: tokenizer.decode([other]), prob })),
        });
      },
      end() {},
    },
  };
}

// On WASM a generation step only awaits microtasks, which starves macrotasks: kernels resume
// Python (streamed chunks, cancel() from a widget) through setTimeout. Yield one per step.
function yieldBeforeEachStep(model) {
  if (typeof model?.forward !== 'function') {
    return;
  }
  const forward = model.forward.bind(model);
  model.forward = async (...args) => {
    await new Promise((resolve) => setTimeout(resolve, 0));
    return forward(...args);
  };
}

export { tokenRecorder, yieldBeforeEachStep };
