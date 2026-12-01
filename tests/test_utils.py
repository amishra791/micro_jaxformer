from micro_jaxformer.config import ModelConfig, OptimConfig, MeshConfig, DataConfig
from micro_jaxformer.parallelism.sharding import ShardingRules, build_mesh, init_sharded
from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.optim.factory import build_optimizer

from flax import nnx

import tiktoken

def build_sharded_state(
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