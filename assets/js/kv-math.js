/*
  The arithmetic of /tools/kv-cache-calculator/: what a language model keeps in memory for every token it has read.
  KV.read(config.json) turns a config from Hugging Face into kinds of layers and their order,
  KV.cache(model, tokens, bytes) counts one conversation. No page in here, so bin/kv-models.mjs uses the same file.

  A kind of layer keeps
    per    numbers for every token of the text, without end;
    near   numbers for every token inside a window of `span` tokens;
    fixed  bytes whatever the length of the text (the state of Mamba, of linear attention, of a convolution).

  CHECKED lists the architectures whose count was compared with the caches of the transformers library itself.
*/
(function (root) {
  "use strict";

  const CHECKED = (
    "llama llama4 mistral mistral3 ministral3 mixtral qwen2 qwen2_moe qwen2_5_vl qwen3 qwen3_moe qwen3_next qwen3_5 qwen3_5_moe qwen4_moe qwen4_exp " +
    "gemma2 gemma3 gemma3n gemma4 gpt_oss deepseek_v2 deepseek_v3 deepseek_v32 deepseek_v4 deepseek_v41 kimi_k2 kimi_k25 kimi_linear glm4 glm4_moe glm4_moe_lite glm5_next glm_moe_dsa " +
    "phi3 minicpm3 minicpm5_moe minimax_m2 granitemoehybrid nemotron_h lfm2 lfm2_moe lfm3 olmo3 smollm3 falcon falcon_h1 starcoder2 ernie4_5_moe exaone4 granite bloom gptj stablelm gpt2 opt muse_glimmer inkling2_loop"
  ).split(" ");

  function first() {
    for (let i = 0; i < arguments.length; i += 1) if (arguments[i] !== undefined && arguments[i] !== null) return arguments[i];
    return undefined;
  }

  // The part of the config that describes the text model
  function textPart(raw) {
    const inner = raw.text_config || raw.llm_config || raw.language_config || (raw.thinker_config && raw.thinker_config.text_config);
    return inner && typeof inner === "object" ? textPart(inner) : raw;
  }

  // What every layer does: "full", "window", "state" (a fixed state), "none", or a number, DeepSeek V4's compression
  function layerTypes(c, total, type) {
    const range = Array.from({ length: total }, (_, i) => i);
    const span = c.use_sliding_window === false ? 0 : first(c.sliding_window, c.sliding_window_size, 0);

    if (Array.isArray(c.compress_ratios)) return c.compress_ratios.slice(0, total);
    const listed = c.layer_types || c.layers_block_type;
    if (Array.isArray(listed) && listed.length) {
      return listed.map((t) => {
        if (/sliding|local|chunked/.test(t)) return "window";
        if (/linear|mamba|conv|recurrent|ssm/.test(t)) return "state";
        return /attention|full|global|sparse|hybrid/.test(t) ? "full" : "none";
      });
    }
    if (typeof c.hybrid_override_pattern === "string") {
      return Array.from(c.hybrid_override_pattern, (t) => (t === "*" ? "full" : t === "M" ? "state" : "none"));
    }
    if (c.attn_layer_period) return range.map((i) => (i % c.attn_layer_period === (c.attn_layer_offset || 0) ? "full" : "state"));
    const attentive = c.attn_layer_indices || c.full_attn_idxs;
    if (Array.isArray(attentive)) return range.map((i) => (attentive.includes(i) ? "full" : "state"));
    if (c.linear_attn_config && Array.isArray(c.linear_attn_config.full_attn_layers)) {
      const from = (c.linear_attn_config.kda_layers || []).includes(0) ? 0 : 1; // Kimi counts layers from one
      return range.map((i) => (c.linear_attn_config.full_attn_layers.includes(i + from) ? "full" : "state"));
    }
    if (c.full_attention_interval || type === "qwen3_next") {
      const every = c.full_attention_interval || 4;
      return range.map((i) => ((i + 1) % every ? "state" : "full"));
    }
    if (Array.isArray(c.layer_group_size)) return c.layer_group_size.map((t) => (t ? "state" : "full"));
    if (Array.isArray(c.local_layer_ids)) return range.map((i) => (c.local_layer_ids.includes(i) ? "window" : "full"));
    if (Array.isArray(c.no_rope_layers) && c.no_rope_layers.length && c.attention_chunk_size)
      return c.no_rope_layers.map((rope) => (rope ? "window" : "full"));
    if (span) {
      const every = type === "gemma2" ? 2 : first(c.sliding_window_pattern, c._sliding_window_pattern, /^gemma3/.test(type) ? 6 : 0);
      if (typeof every === "string") return range.map((i) => (every[i % every.length] === "L" ? "window" : "full"));
      if (every) return range.map((i) => ((i + 1) % every ? "window" : "full"));
      if (c.use_sliding_window && c.max_window_layers) return range.map((i) => (i >= c.max_window_layers ? "window" : "full"));
      return range.map(() => "window");
    }
    return range.map(() => "full");
  }

  // The state of a recurrent layer in bytes. The libraries keep it in 32-bit floats, its short convolution in 16-bit ones.
  function stateBytes(c, type) {
    const hidden = c.hidden_size;
    if (c.linear_num_value_heads) {
      const key = c.linear_num_key_heads * c.linear_key_head_dim;
      const value = c.linear_num_value_heads * c.linear_value_head_dim;
      return value * c.linear_key_head_dim * 4 + (2 * key + value) * (c.linear_conv_kernel_dim || 4) * 2;
    }
    if (c.linear_attn_config && c.linear_attn_config.num_heads) {
      const l = c.linear_attn_config;
      return l.num_heads * l.head_dim * l.head_dim * 4 + 3 * l.num_heads * l.head_dim * (l.short_conv_kernel_size || 4) * 2;
    }
    if (c.conv_L_cache) return hidden * c.conv_L_cache * 2;
    const state = first(c.mamba_d_state, c.ssm_state_size, c.state_size, 16);
    const kernel = first(c.mamba_d_conv, c.conv_kernel, 4);
    const parts = first(c.mamba_n_heads, c.mamba_num_heads, 0) * first(c.mamba_d_head, c.mamba_head_dim, 0);
    const inner = parts || first(c.mamba_d_ssm, first(c.mamba_expand, c.expand, 2) * hidden);
    if (type === "jamba") return inner * (state + kernel) * 2;
    const groups = first(c.mamba_n_groups, c.n_groups, 8);
    return inner * state * 4 + (inner + 2 * groups * state) * kernel * 2;
  }

  function read(raw) {
    const c = textPart(raw);
    const type = String(c.model_type || raw.model_type || "").replace(/_text$/, "");
    const outer = String(raw.model_type || type);
    let total = first(c.num_hidden_layers, c.n_layer, c.num_layers, c.n_layers);
    const small = /^gemma3/.test(type) ? { heads: 8, kv: 4, head: 256 } : {}; // Google leaves the defaults out of its configs
    const heads = first(c.num_attention_heads, c.n_head, c.n_heads, small.heads);
    const hidden = first(c.hidden_size, c.n_embd, c.d_model);
    if (!total || !heads || !hidden) return null;

    const oneHead = type === "falcon" && c.multi_query !== false && !c.new_decoder_architecture;
    const kv = first(
      c.num_key_value_heads,
      c.num_kv_heads,
      c.multi_query_group_num,
      c.attn_config && c.attn_config.kv_n_heads,
      small.kv,
      oneHead ? 1 : heads
    );
    const head = c.head_dim || small.head || Math.floor(hidden / heads);
    const latent = Boolean(c.kv_lora_rank);
    const types = layerTypes(c, total, type);
    const span = first(c.use_sliding_window === false ? 0 : first(c.sliding_window, c.sliding_window_size, c.attention_chunk_size), 0);
    const index = c.index_n_heads && c.index_head_dim ? c.index_head_dim / (c.index_kpool_compress ? c.index_kpool : c.index_compress_ratio || 1) : 0;
    const guide = c.indexer_head_dim ? (c.indexer_head_dim * (c.indexer_kv_heads || 1)) / (c.indexer_compress_ratio || 1) : 0;
    const shared = c.num_kv_shared_layers ? total - c.num_kv_shared_layers : Infinity;

    // GLM lets several layers in a row use one index
    function ownIndex(i) {
      if (Array.isArray(c.indexer_types)) return c.indexer_types[i] !== "shared";
      if (!c.index_topk_freq || c.index_topk_freq < 2) return true;
      return Math.max(i - first(c.index_skip_topk_offset, 2) + 1, 0) % c.index_topk_freq === 0;
    }

    const kinds = [];
    const names = [];
    function kindOf(t, i) {
      if (i >= shared || t === "none") return { type: "none" };
      if (t === "state") return { type: "state", fixed: stateBytes(c, type) };
      if (typeof t === "number") {
        // DeepSeek V4: a raw window beside one vector for every `t` tokens, and an index over the finer of the two.
        // V4.1 keeps the vectors in a few layers and the others read them; its report counts 890 bytes a token in FP4.
        const near = { type: "window", near: 2 * kv * head, span: span };
        if (!t || (Array.isArray(c.kv_source_layer_ids) && !c.kv_source_layer_ids.includes(i))) return near;
        const fine = t < 32;
        return { type: "packed", near: near.near, span: span + t, per: (kv * head + (fine ? c.index_head_dim || 0 : 0)) / t, ratio: t };
      }
      if (t === "window") return { type: "window", near: 2 * first(c.swa_num_key_value_heads, kv) * first(c.swa_head_dim, head), span: span };
      if (latent) return { type: "full", per: c.kv_lora_rank + (c.qk_rope_head_dim || 0) + (index && ownIndex(i) ? index : 0) };
      const wide = first(c.num_global_key_value_heads, kv) * first(c.global_head_dim, head);
      const full = { type: "full", per: 2 * wide + guide };
      return type === "falcon_h1" ? Object.assign(full, { fixed: stateBytes(c, type) }) : full; // attention and Mamba side by side
    }
    let order = types.slice(0, Math.max(total, 1)).map((t, i) => {
      const kind = kindOf(t, i);
      const name = JSON.stringify(kind);
      let at = names.indexOf(name);
      if (at < 0) {
        at = names.length;
        names.push(name);
        kinds.push(kind);
      }
      return at;
    });
    // Looped models run their middle layers several times, and every pass has a cache of its own
    if (c.loop_config && c.loop_config.num_passes) {
      const l = c.loop_config;
      const core = order.slice(l.core_start, l.core_end);
      let passes = [];
      for (let i = 0; i < l.num_passes; i += 1) passes = passes.concat(core);
      order = order.slice(0, l.core_start).concat(passes, order.slice(l.core_end));
      total = order.length;
    }

    return {
      type: outer,
      checked: CHECKED.includes(type) || CHECKED.includes(outer),
      layers: total,
      heads: heads,
      kv: latent ? 0 : kv,
      head: head,
      latent: latent ? c.kv_lora_rank + (c.qk_rope_head_dim || 0) : 0,
      max: first(c.max_position_embeddings, c.n_positions, c.model_max_length, c.seq_length, 0),
      kinds: kinds,
      order: order,
    };
  }

  // Bytes of one layer for a text of `tokens` tokens; a layer's fixed state keeps its own precision
  function layer(kind, tokens, bytes) {
    return (kind.per || 0) * tokens * bytes + (kind.near || 0) * Math.min(tokens, kind.span || tokens) * bytes + (kind.fixed || 0);
  }

  function count(model) {
    const n = model.kinds.map(() => 0);
    model.order.forEach((k) => {
      n[k] += 1;
    });
    return n;
  }

  function cache(model, tokens, bytes) {
    const n = count(model);
    return model.kinds.reduce((sum, kind, i) => sum + n[i] * layer(kind, tokens, bytes), 0);
  }

  // The longest text whose cache fits into `room` bytes: the cache only grows, so halve the interval
  function longest(model, room, bytes, limit) {
    if (cache(model, 1, bytes) > room) return 0;
    if (cache(model, limit, bytes) <= room) return limit;
    let low = 1;
    let high = limit;
    while (high - low > 1) {
      const middle = Math.floor((low + high) / 2);
      if (cache(model, middle, bytes) <= room) low = middle;
      else high = middle;
    }
    return low;
  }

  // Cards as nvidia-smi sees them, in MiB: an advertised gigabyte of a card is 1024³ bytes, some of it kept by the card itself
  const CARDS = [
    { id: "3060", name: "RTX 3060", gb: 12, mib: 12288 },
    { id: "t4", name: "T4", gb: 16, mib: 15360 },
    { id: "5080", name: "RTX 5080", gb: 16, mib: 16303 },
    { id: "4090", name: "RTX 4090", gb: 24, mib: 24564 },
    { id: "l4", name: "L4", gb: 24, mib: 23034 },
    { id: "5090", name: "RTX 5090", gb: 32, mib: 32607 },
    { id: "a100", name: "A100", gb: 40, mib: 40960 },
    { id: "l40s", name: "L40S", gb: 48, mib: 46068 },
    { id: "h100", name: "H100", gb: 80, mib: 81559 },
    { id: "pro6000", name: "RTX PRO 6000", gb: 96, mib: 97887 },
    { id: "h200", name: "H200", gb: 141, mib: 143771 },
  ];

  // Bits a weight takes in the usual files, measured on GGUF and FP8 repositories: the scales and the layers left alone count too
  const BITS = { b16: 16, q8: 8.5, q6: 6.6, q5: 5.7, q4: 4.9 };

  const USABLE = 0.9; // of a card; the rest is left to activations and the framework

  function cardsNeeded(bytes, mib) {
    return Math.max(1, Math.ceil(bytes / (mib * 1048576 * USABLE)));
  }

  const KV = {
    read: read,
    layer: layer,
    count: count,
    cache: cache,
    longest: longest,
    cardsNeeded: cardsNeeded,
    checked: CHECKED,
    cards: CARDS,
    bits: BITS,
    usable: USABLE,
  };
  if (typeof module === "object" && module.exports) module.exports = KV;
  else root.KV = KV;
})(typeof self === "undefined" ? this : self);
