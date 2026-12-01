import jax
import jax.numpy as jnp
import jax.random as jr

import optax
from flax import nnx

from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.config import ModelConfig, OptimConfig, DataConfig, TrainConfig, MeshConfig
from micro_jaxformer.optim.factory import build_optimizer
from micro_jaxformer.data.loader import Batch, build_dataloader, load_meta_file
from micro_jaxformer.eval.intrinsic import cross_entropy_loss, loss_fn_with_aux, evaluate_bpb, compute_moe_telemetry
from micro_jaxformer.parallelism.sharding import build_mesh, replicate_state, shard_batch, replicated_sharding, measure_state_memory, init_sharded, ShardingRules, batch_sharding
from micro_jaxformer.model.moe import update_router_biases
from micro_jaxformer.model.norms_pos import RMSNorm, compute_rope_cos_sin, apply_rope

import tiktoken


@nnx.jit
def train_step(model, optimizer, batch) -> jax.Array:
    grad_fn = nnx.value_and_grad(loss_fn_with_aux, has_aux=True)
    (total_loss, (ce_loss, aux)), grads = grad_fn(model, batch)
    optimizer.update(model, grads)

    if model.cfg.n_experts > 0 and model.cfg.balance_mode == "aux_loss_free":
        update_router_biases(model, aux)

    return total_loss, ce_loss, aux


@nnx.jit
def _forward_at_pos(model, tokens: jax.Array, pos: jax.Array) -> jax.Array:
  # shape (b, buf_len), so it compiles once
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


def init_model_and_optimizer(
        model_config: ModelConfig, 
        optim_config: OptimConfig, 
        mesh_config: MeshConfig, 
        data_config: DataConfig = DataConfig(data_dir="tinystories")
    ):
    mesh = build_mesh(mesh_config)
    sharding_rules = ShardingRules(mesh=mesh, fold_ep_into_data=mesh_config.fold_ep_into_data)

    enc = tiktoken.get_encoding(data_config.tokenizer_name)
    vocab_size = enc.max_token_value + 1

    def _init_model_and_optimizer():
        rngs = nnx.Rngs(0)
        model = Transformer(model_config, rngs=rngs, sharding_rules=sharding_rules)
        optimizer = build_optimizer(model, optim_config, max_steps=2000)

        return model, optimizer

    sharded_model, sharded_optimizer = init_sharded(_init_model_and_optimizer, mesh)

    return sharded_model, sharded_optimizer, mesh



def train(
    model_config: ModelConfig,
    optim_config: OptimConfig,
    data_config: DataConfig,
    train_config: TrainConfig,
    mesh_config: MeshConfig | None = MeshConfig(dp=1, fsdp=2, tp=2, ep=1, fold_ep_into_data=True)
):  
    sharded_model, sharded_optimizer, mesh = init_model_and_optimizer(model_config, optim_config, mesh_config, data_config)

    meta = load_meta_file(data_config)
    bytes_per_token = meta['total_utf8_bytes'] / meta['total_tokens']

    memory_report = measure_state_memory(sharded_model, sharded_optimizer)
    print(memory_report)

    train_loader = build_dataloader(data_config, "train")
    train_loader = (shard_batch(batch, mesh, fold_ep_into_data=mesh_config.fold_ep_into_data) for batch in train_loader)

    validation_sample_rng = jr.key(1)
    enc = tiktoken.get_encoding(data_config.tokenizer_name)
    prompt_tokens = jnp.array(enc.encode_batch(["Once upon a time"]))
    prompt_tokens = jax.device_put(prompt_tokens, replicated_sharding(mesh))

    with jax.set_mesh(mesh):
        for i in range(train_config.max_steps):
            train_batch = next(train_loader)
            train_total_loss, train_ce_loss, train_aux = train_step(sharded_model, sharded_optimizer, train_batch)

            train_moe_telemetry = compute_moe_telemetry(train_aux, model_config.n_dense_prefix_layers)

            if i % train_config.log_every == 0: 
                print(f"Train total loss at step {i}: {train_total_loss}")
                print(f"Train CE loss at step {i}: {train_ce_loss}")
            if i % (train_config.log_every * 4) == 0: 
                print(f"Train telemetry at step {i}: {train_moe_telemetry}")

            if i % train_config.eval_every == 0:
                validation_loader = build_dataloader(data_config, "validation")
                validation_loader = (shard_batch(batch, mesh, fold_ep_into_data=mesh_config.fold_ep_into_data) for batch in validation_loader)
                val_stats = evaluate_bpb(sharded_model, validation_loader, train_config.num_eval_batches, bytes_per_token)
                generated_tokens = generate(sharded_model, prompt_tokens, max_new_tokens=10, temperature=0.0, top_k=40, rng=validation_sample_rng)
                decoded_tokens = enc.decode_batch(generated_tokens)
                print(f"Valiation stats at step {i}: {val_stats}")
                print(f"Generated tokens at step {i}: {decoded_tokens}")
            

if __name__ == '__main__':

    data_config = DataConfig(
        data_dir="tinystories"
    )

    enc = tiktoken.get_encoding(data_config.tokenizer_name)
    vocab_size = enc.max_token_value + 1
    vocab_size = vocab_size if vocab_size % 2 == 0 else vocab_size + 1

    model_config = ModelConfig(
        d_model=256,
        d_ff=768,
        n_kv_heads=4,
        n_heads=8, 
        head_dim=32,
        vocab_size=vocab_size,
        n_layers=6,
        n_experts=16,
        top_k=2,
        d_expert=384,
        n_dense_prefix_layers=1,
        gate_score_fn="softmax",
        norm_topk_prob=True,
        capacity_factor=8.0,
        dispatch_mode="padded",
        dtype=jnp.float32
    )
    optim_config = OptimConfig(
        lr=1e-3,
        warmup_steps=200,
        decay_steps=800,
        schedule="wsd"
    )
    train_config = TrainConfig(
        log_every=100,
        eval_every=200,
        max_steps=1000
    )

    train(model_config, optim_config, data_config, train_config)


    