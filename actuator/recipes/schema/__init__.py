"""The recipe: every setting as one field, its place, its default and why, and reading a file."""

from actuator.recipes.schema.control import ControlConfig as ControlConfig
from actuator.recipes.schema.defaults import GRPO_GENERATIONS as GRPO_GENERATIONS
from actuator.recipes.schema.fields import (
    ASYNC_DEFAULT_LOSS as ASYNC_DEFAULT_LOSS,
    ASYNC_IMPORTANCE_SAMPLING_MODE as ASYNC_IMPORTANCE_SAMPLING_MODE,
    ASYNC_LOSSES as ASYNC_LOSSES,
    BY_TRL as BY_TRL,
    DPO_LOSSES as DPO_LOSSES,
    FAST_PATH_PARTS as FAST_PATH_PARTS,
    HARBOR as HARBOR,
    HEADS as HEADS,
    MANAGED_ENV_PREFIXES as MANAGED_ENV_PREFIXES,
    METHODS as METHODS,
    OPENENV as OPENENV,
    OWN_TEACHER as OWN_TEACHER,
    PREFERENCES as PREFERENCES,
    TRAINED as TRAINED,
    TRL_GRPO_LOSSES as TRL_GRPO_LOSSES,
    VECTORS as VECTORS,
    VERIFIERS as VERIFIERS,
    VLLM_ADAPTER_SLOTS as VLLM_ADAPTER_SLOTS,
    WRITERS as WRITERS,
    about as about,
    is_gguf_source as is_gguf_source,
    moves_base as moves_base,
    offload_layers_active as offload_layers_active,
    rollout_kv_cache_mode as rollout_kv_cache_mode,
    run_dtype as run_dtype,
    vllm_lora_rank as vllm_lora_rank,
    vllm_weight_sharing_active as vllm_weight_sharing_active,
)
from actuator.recipes.schema.places import (
    Setting as Setting,
    bare_names as bare_names,
    every_setting as every_setting,
    put as put,
    settings as settings,
    value_at as value_at,
)
from actuator.recipes.schema.recipe import (
    ApplianceRecipe as ApplianceRecipe,
    FieldProblem as FieldProblem,
    RecipeValidationError as RecipeValidationError,
    hub_source as hub_source,
    load_recipe as load_recipe,
    load_recipe_or_pipeline as load_recipe_or_pipeline,
    load_spec as load_spec,
    parse_recipe as parse_recipe,
    problems_in as problems_in,
    read_document as read_document,
    recipe_config_dict as recipe_config_dict,
)
from actuator.recipes.schema.sections import (
    BudgetSection as BudgetSection,
    LoRASettings as LoRASettings,
    Measurement as Measurement,
    TrainingSettings as TrainingSettings,
)
from actuator.recipes.schema.transform import TransformSection as TransformSection
