from micro_jaxformer.config import ModelConfig, OptimConfig, DataConfig, TrainConfig, MeshConfig
from micro_jaxformer.parallelism.sharding import ShardingRules, build_mesh, init_sharded, shard_batch, replicated_sharding, measure_state_memory
from micro_jaxformer.model.transformer import Transformer, get_param_count
from micro_jaxformer.optim.factory import build_optimizer
from micro_jaxformer.model.moe import update_router_biases
from micro_jaxformer.eval.intrinsic import compute_moe_telemetry, evaluate_bpb, loss_fn
from micro_jaxformer.data.loader import Batch, build_dataloader, load_meta_file
from micro_jaxformer.train.logging import write_json, log_metrics

import jax
import jax.numpy as jnp
import jax.random as jr

from flax import nnx

import tiktoken
from pathlib import Path
from dataclasses import asdict
import time


def init_model_and_optimizer(
        model_config: ModelConfig, 
        optim_config: OptimConfig, 
        mesh_config: MeshConfig, 
        train_config: TrainConfig,
    ):
    mesh = build_mesh(mesh_config)
    sharding_rules = ShardingRules(mesh=mesh, fold_ep_into_data=mesh_config.fold_ep_into_data)

    def _init_model_and_optimizer():
        rngs = nnx.Rngs(train_config.seed)
        model = Transformer(model_config, rngs=rngs, sharding_rules=sharding_rules)
        optimizer = build_optimizer(model, optim_config, max_steps=train_config.max_steps)

        return model, optimizer

    sharded_model, sharded_optimizer = init_sharded(_init_model_and_optimizer, mesh)

    return sharded_model, sharded_optimizer, mesh

@nnx.jit
def train_step(model, optimizer, batch) -> jax.Array:
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (total_loss, (ce_loss, aux)), grads = grad_fn(model, batch)
    optimizer.update(model, grads)

    if model.cfg.n_experts > 0:
        if model.cfg.balance_mode == "aux_loss_free":
            update_router_biases(model, aux)

        return total_loss, ce_loss, aux

    return total_loss


@nnx.jit
def _forward_at_pos(model, tokens: jax.Array, pos: jax.Array) -> jax.Array:
  # static shape (b, buf_len), so it compiles once
  logits = model(tokens)                     
  return logits[:, pos, :].astype(jnp.float32)


def generate(
    model,
    prompt_tokens,
    max_new_tokens: int,
    *,
    rng: jax.Array,
    temperature: float = 1.0,
    top_k: int | None = None,
    max_seq_len: int | None = None,
) -> jax.Array:
  assert temperature >= 0
  if top_k is not None:
    assert top_k >= 1

  b, s0 = prompt_tokens.shape
  total_len = s0 + max_new_tokens
  buf_len = max_seq_len if max_seq_len is not None else total_len

  out = jnp.zeros((b, max(total_len, buf_len)), dtype=prompt_tokens.dtype)
  out = jax.device_put(out, prompt_tokens.sharding)
  out = out.at[:, :s0].set(prompt_tokens)

  for i in range(max_new_tokens):
    cur_len = s0 + i
    if cur_len <= buf_len:
      context = out[:, :buf_len]
      pos = cur_len - 1
    else:
      context = out[:, cur_len - buf_len : cur_len]
      pos = buf_len - 1

    logits = _forward_at_pos(model, context, jnp.asarray(pos, dtype=jnp.int32))

    if temperature == 0.0:
      next_tok = jnp.argmax(logits, axis=-1)
    else:
      V = logits.shape[-1]
      rng, step_key = jr.split(rng)
      logits = logits / temperature
      if top_k is not None and top_k < V:
        vals, indices = jax.lax.top_k(logits, k=top_k)
        sampled_idx = jr.categorical(step_key, vals, axis=-1)[:, None]
        next_tok = jnp.take_along_axis(indices, sampled_idx, axis=-1)[:, 0]
      else:
        next_tok = jr.categorical(step_key, logits, axis=-1)

    out = out.at[:, cur_len].set(next_tok)

  return out[:, :total_len]

def _write_train_run_configs(run_dir, model_config, optim_config, data_config, train_config, mesh_config):
    write_json(
      run_dir / "config.json",
      {
          "model": asdict(model_config),
          "optimizer": asdict(optim_config),
          "data": asdict(data_config),
          "training": asdict(train_config),
          "mesh": asdict(mesh_config),
          "params": {
              "total": get_param_count(model_config),
              "active": get_param_count(
                  model_config,
                  active_only=True,
              ),
              "non_embedding": get_param_count(
                  model_config,
                  include_embeddings=False,
              ),
              "active_non_embedding": get_param_count(
                  model_config,
                  include_embeddings=False,
                  active_only=True,
              ),
          },
      },
  )

def train(
    model_config: ModelConfig,
    optim_config: OptimConfig,
    data_config: DataConfig,
    train_config: TrainConfig,
    mesh_config: MeshConfig | None = MeshConfig(dp=1, fsdp=2, tp=2, ep=1, fold_ep_into_data=True),
    run_dir: Path | None = None,
):  
    is_moe = model_config.n_experts > 0
    sharded_model, sharded_optimizer, mesh = init_model_and_optimizer(model_config, optim_config, mesh_config, train_config)

    meta = load_meta_file(data_config)
    val_meta = meta["split_stats"]["validation"]
    bytes_per_token = val_meta['total_utf8_bytes'] / val_meta['total_tokens']

    tokens_per_step = data_config.batch_size * data_config.seq_len

    memory_report = measure_state_memory(sharded_model, sharded_optimizer)
    print(memory_report)

    if run_dir is not None:
      run_dir = Path(run_dir)
      run_dir.mkdir(parents=True, exist_ok=False)

      _write_train_run_configs(run_dir, model_config, optim_config, data_config, train_config, mesh_config)

    
    train_loader = build_dataloader(data_config, "train")
    train_loader = (shard_batch(batch, mesh, fold_ep_into_data=mesh_config.fold_ep_into_data) for batch in train_loader)

    validation_sample_rng = jr.key(1)
    enc = tiktoken.get_encoding(data_config.tokenizer_name)
    prompt_tokens = jnp.array(enc.encode_batch(["Once upon a time"]))
    prompt_tokens = jax.device_put(prompt_tokens, replicated_sharding(mesh))

    with jax.set_mesh(mesh):
        start_time = time.perf_counter()
        for i in range(1, train_config.max_steps + 1):
            train_batch = next(train_loader)

            if is_moe:
                train_total_loss, train_ce_loss, train_aux = train_step(sharded_model, sharded_optimizer, train_batch)
            else:
               train_total_loss = train_step(sharded_model, sharded_optimizer, train_batch)

            if i % train_config.log_every == 0 or i == 1 or i == train_config.max_steps: 
                if not is_moe:
                    train_ce_loss = train_total_loss

                jax.block_until_ready(train_total_loss)
                train_metrics = {
                    "step": i,
                    "tokens_seen": i * tokens_per_step,
                    "elapsed_seconds": time.perf_counter() - start_time,
                    "train_total_loss": train_total_loss,
                    "train_ce_loss": train_ce_loss,
                }
                if is_moe:
                    train_moe_telemetry = compute_moe_telemetry(train_aux, model_config.n_dense_prefix_layers)
                    train_metrics.update(train_moe_telemetry._asdict())
                    train_metrics["expert_counts"] = train_aux.expert_counts[model_config.n_dense_prefix_layers:]

                if run_dir is not None:
                  log_metrics(
                      run_dir / "train_metrics.jsonl",
                      train_metrics,
                  )
                print(train_metrics, flush=True)
                

            if i % train_config.eval_every == 0 or i == 1 or i == train_config.max_steps:
                validation_loader = build_dataloader(data_config, "validation")
                validation_loader = (shard_batch(batch, mesh, fold_ep_into_data=mesh_config.fold_ep_into_data) for batch in validation_loader)
                val_stats = evaluate_bpb(sharded_model, validation_loader, train_config.num_eval_batches, bytes_per_token)
                jax.block_until_ready(val_stats["val_loss"])
                val_metrics = {
                   "step": i, 
                   "tokens_seen": i * tokens_per_step,
                   "elapsed_seconds": time.perf_counter() - start_time,
                }
                val_metrics.update(val_stats)
                if run_dir is not None:
                    log_metrics(
                        run_dir / "val_metrics.jsonl",
                        val_metrics,
                    )
                print(val_metrics, flush=True)
                if train_config.generate_samples:
                  generated_tokens = generate(sharded_model, prompt_tokens, max_new_tokens=10, temperature=0.0, top_k=40, rng=validation_sample_rng)
                  decoded_tokens = enc.decode_batch(generated_tokens.tolist())
                  print(f"Generated tokens at step {i}: {decoded_tokens}")