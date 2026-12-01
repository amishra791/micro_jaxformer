import jax
import jax.numpy as jnp
import jax.random as jr

import optax
from flax import nnx

from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.config import ModelConfig, OptimConfig, DataConfig, TrainConfig, MeshConfig
from micro_jaxformer.optim.factory import build_optimizer
from micro_jaxformer.data.loader import Batch, build_dataloader, load_meta_file
from micro_jaxformer.eval.intrinsic import cross_entropy_loss, loss_fn, evaluate_bpb
from micro_jaxformer.parallelism.sharding import build_mesh, replicate_state, shard_batch, replicated_sharding, measure_state_memory, init_sharded, ShardingRules

import tiktoken


@nnx.jit
def train_step(model, optimizer, batch) -> jax.Array:
    grad_fn = nnx.value_and_grad(loss_fn)
    loss, grads = grad_fn(model, batch)
    optimizer.update(model, grads)
    return loss


def generate(
    model, 
    prompt_tokens,
    max_new_tokens: int,
    *, 
    rng: jax.Array,
    temperature: float = 1.0,
    top_k: int | None = None,
    max_seq_len: int | None = None
) -> jax.Array:
    assert temperature >= 0
    if top_k is not None: 
        assert top_k >= 1

    b, s0 = prompt_tokens.shape
    out = jnp.zeros((b, s0 + max_new_tokens), dtype=prompt_tokens.dtype)
    out = out.at[:, :s0].set(prompt_tokens)
    for i in range(max_new_tokens):
        if max_seq_len is not None:
            end_idx = s0 + i
            start_idx = max(0, end_idx - max_seq_len)
        else:
            end_idx = s0 + i
            start_idx = 0
        context = out[:, start_idx:end_idx]
        
        logits = model(context)[:, -1, :].astype(jnp.float32)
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
        
        out = out.at[:, s0 + i].set(next_tok)

    return out


def overfit():
    model_config = ModelConfig(
                d_model=64,
                d_ff=128,
                n_kv_heads=2,
                n_heads=4, 
                head_dim=16,
                vocab_size=64,
                n_layers=1,
                tie_word_embeddings=False,
            )
    optim_config = OptimConfig(
        lr=3e-3,
        weight_decay=0.01
    )

    rngs = nnx.Rngs(0)
    model = Transformer(model_config, rngs=rngs)
    optimizer = build_optimizer(model, optim_config)

    seq = jnp.array([
        [1,2,3,4,1,2,3,4,1],
        [10,11,12,13,10,11,12,13,10]
    ])
    batch = Batch(tokens=seq[:, :-1], targets=seq[:, 1:])


    for i in range(100):
        loss = train_step(model, optimizer, batch)
        if i % 20 == 0:
            print(loss)

    prompt_tokens = jnp.array((
        [1, 2],
        [10, 11],
    ))
    sample_rng = jr.key(1)
    out = generate(
        model, 
        prompt_tokens, 
        max_new_tokens=8,
        rng=sample_rng
    )
    print(out)


def init_model_and_optimizer(
        model_config: ModelConfig, 
        optim_config: OptimConfig, 
        mesh_config: MeshConfig, 
        data_config: DataConfig = DataConfig(data_dir="tinystories")
    ):
    mesh = build_mesh(mesh_config)
    sharding_rules = ShardingRules(mesh=mesh)

    enc = tiktoken.get_encoding(data_config.tokenizer_name)
    vocab_size = enc.max_token_value + 1

    def _init_model_and_optimizer():
        rngs = nnx.Rngs(0)
        model = Transformer(model_config, rngs=rngs, sharding_rules=sharding_rules)
        optimizer = build_optimizer(model, optim_config, max_steps=1000)

        return model, optimizer

    sharded_model, sharded_optimizer = init_sharded(_init_model_and_optimizer, mesh)

    return sharded_model, sharded_optimizer, mesh



def train(
    model_config: ModelConfig,
    optim_config: OptimConfig,
    data_config: DataConfig,
    train_config: TrainConfig,
    mesh_config: MeshConfig | None = MeshConfig(dp=1, fsdp=2, tp=2)
):  
    sharded_model, sharded_optimizer, mesh = init_model_and_optimizer(model_config, optim_config, mesh_config, data_config)

    meta = load_meta_file(data_config)
    bytes_per_token = meta['total_utf8_bytes'] / meta['total_tokens']

    memory_report = measure_state_memory(sharded_model, sharded_optimizer)
    print(memory_report)

    train_loader = build_dataloader(data_config, "train")
    train_loader = (shard_batch(batch, mesh) for batch in train_loader)

    validation_sample_rng = jr.key(1)
    enc = tiktoken.get_encoding(data_config.tokenizer_name)
    prompt_tokens = jnp.array(enc.encode_batch(["Once upon a time"]))
    prompt_tokens = jax.device_put(prompt_tokens, replicated_sharding(mesh))

    with jax.set_mesh(mesh):
        for i in range(train_config.max_steps):
            train_batch = next(train_loader)
            train_loss = train_step(sharded_model, sharded_optimizer, train_batch)

            if i % train_config.log_every == 0: 
                print(f"Train loss at step {i}: {train_loss}")

            if i % train_config.eval_every == 0:
                validation_loader = build_dataloader(data_config, "validation")
                validation_loader = (shard_batch(batch, mesh) for batch in validation_loader)
                val_stats = evaluate_bpb(sharded_model, validation_loader, train_config.num_eval_batches, bytes_per_token)
                generated_tokens = generate(sharded_model, prompt_tokens, max_new_tokens=10, rng=validation_sample_rng)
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
    )
    optim_config = OptimConfig(
        lr=1e-3,
        warmup_steps=100,
        decay_steps=200,
        schedule="wsd"
    )
    train_config = TrainConfig()

    train(model_config, optim_config, data_config, train_config)


    