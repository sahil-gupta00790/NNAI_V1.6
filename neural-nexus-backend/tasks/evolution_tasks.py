# tasks/evolution_tasks.py

from app.core.celery_app import celery_app
from celery import current_task, Task
import time
import random
import os
import numpy as np
import torch
import logging
from typing import List, Dict, Any, Tuple
import redis
from celery.exceptions import SoftTimeLimitExceeded

# Use config settings imported via Celery context or directly
from app.core.config import settings
# --- Import ALL helper functions ---
from app.utils.evolution_helpers import (
    load_pytorch_model, flatten_weights, load_task_eval_function,
    evaluate_population_step, load_weights_from_flat,
    decode_hyperparameters,
    # Selection
    select_parents_tournament,
    select_parents_roulette,
    # Crossover
    crossover_one_point,
    crossover_uniform,
    crossover_average,
    # Mutation
    mutate_hyperparams_gaussian,
    mutate_weights_gaussian,
    mutate_weights_uniform_random,
    
)

logger = logging.getLogger(__name__)

STANDARD_EVAL_SCRIPT_PATH = settings.STANDARD_EVAL_SCRIPT_PATH
RESULT_DIR = settings.RESULT_DIR
os.makedirs(RESULT_DIR, exist_ok=True)

# --- Helper Function for Diversity (Modified) ---
def calculate_population_diversity(population: list[np.ndarray], num_hyperparams: int) -> float:
    """Calculates average pairwise Euclidean distance between the weight vectors."""
    if not population or len(population) < 2 or num_hyperparams < 0: return 0.0
    num_individuals = len(population)
    weight_vectors = [ind[num_hyperparams:] for ind in population if isinstance(ind, np.ndarray) and len(ind) > num_hyperparams]
    if len(weight_vectors) < 2: return 0.0
    flat_weights = [w.flatten() for w in weight_vectors]
    if len(flat_weights) < 2: return 0.0
    first_len = len(flat_weights[0])
    consistent_weights = [w for w in flat_weights if len(w) == first_len]
    num_consistent = len(consistent_weights)
    if num_consistent < 2:
        logger.debug("Less than 2 consistent weight vectors for diversity calc.") # Less alarming
        return 0.0
    if num_consistent < num_individuals:
         logger.debug(f"Using {num_consistent}/{num_individuals} individuals for diversity.") # Less alarming
    total_distance = 0.0
    num_pairs = 0
    for i in range(num_consistent):
        for j in range(i + 1, num_consistent):
            try:
                # Using float32 for potentially better performance on norm
                distance = np.linalg.norm(consistent_weights[i].astype(np.float32) - consistent_weights[j].astype(np.float32))
                total_distance += distance
                num_pairs += 1
            except (ValueError, FloatingPointError) as e: # Catch potential FP errors
                 logger.warning(f"Error calculating distance between individuals {i} and {j}: {e}")
    return float(total_distance / num_pairs) if num_pairs > 0 else 0.0

# --- Task Base Class with Retry ---
class EvolutionTaskWithRetry(Task):
    autoretry_for = (Exception,)
    retry_kwargs = {'max_retries': 2}
    retry_backoff = True
    retry_backoff_max = 7000
    retry_jitter = False
    acks_late = True
    reject_on_worker_lost = True

# tasks/evolution_tasks.py

from app.core.celery_app import celery_app
from celery import current_task, Task
import time
import random
import os
import numpy as np
import torch
import logging
from typing import List, Dict, Any, Tuple
import redis
from celery.exceptions import SoftTimeLimitExceeded

# Use config settings imported via Celery context or directly
from app.core.config import settings
# --- Updated imports for NSGA-II ---
from app.utils.evolution_helpers import (
    load_pytorch_model, flatten_weights, load_task_eval_function,
    load_weights_from_flat, decode_hyperparameters,
    # NSGA-II Specific Helpers
    evaluate_population_multi_objective,
    fast_non_dominated_sort,
    calculate_crowding_distance,
    select_parents_nsga2,
    # Selection (Kept for fallback if needed)
    select_parents_tournament,
    select_parents_roulette,
    # Crossover
    crossover_one_point,
    crossover_uniform,
    crossover_average,
    # Mutation
    mutate_hyperparams_gaussian,
    mutate_weights_gaussian,
    mutate_weights_uniform_random
)

logger = logging.getLogger(__name__)

STANDARD_EVAL_SCRIPT_PATH = settings.STANDARD_EVAL_SCRIPT_PATH
RESULT_DIR = settings.RESULT_DIR
os.makedirs(RESULT_DIR, exist_ok=True)

# --- Helper Function for Diversity ---
def calculate_population_diversity(population: list[np.ndarray], num_hyperparams: int) -> float:
    """Calculates average pairwise Euclidean distance between the weight vectors."""
    if not population or len(population) < 2 or num_hyperparams < 0: return 0.0
    num_individuals = len(population)
    weight_vectors = [ind[num_hyperparams:] for ind in population if isinstance(ind, np.ndarray) and len(ind) > num_hyperparams]
    if len(weight_vectors) < 2: return 0.0
    flat_weights = [w.flatten() for w in weight_vectors]
    first_len = len(flat_weights[0])
    consistent_weights = [w for w in flat_weights if len(w) == first_len]
    num_consistent = len(consistent_weights)
    if num_consistent < 2: return 0.0
    
    total_distance = 0.0
    num_pairs = 0
    for i in range(num_consistent):
        for j in range(i + 1, num_consistent):
            try:
                distance = np.linalg.norm(consistent_weights[i].astype(np.float32) - consistent_weights[j].astype(np.float32))
                total_distance += distance
                num_pairs += 1
            except Exception as e:
                 logger.warning(f"Error calculating distance: {e}")
    return float(total_distance / num_pairs) if num_pairs > 0 else 0.0

# --- Task Base Class with Retry ---
class EvolutionTaskWithRetry(Task):
    autoretry_for = (Exception,)
    retry_kwargs = {'max_retries': 2}
    retry_backoff = True
    retry_backoff_max = 7000
    acks_late = True
    reject_on_worker_lost = True

@celery_app.task(bind=True, base=EvolutionTaskWithRetry)
def run_evolution_task(self: Task, model_definition_path: str, task_evaluation_path: str | None, use_standard_eval: bool, initial_weights_path: str | None, config: Dict[str, Any]):
    """ Celery task for NSGA-II evolution with Redis halt check and dynamic heuristics. """
    task_id = self.request.id
    redis_client = None
    halt_key = f"task:halt:{task_id}"

    try:
        # --- 1. Initialize Redis Client ---
        try:
            redis_url = str(settings.REDIS_URL)
            redis_client = redis.from_url(redis_url, decode_responses=True)
            redis_client.ping()
            logger.info(f"[Task {task_id}] Connected to Redis for halt monitoring.")
        except Exception as redis_err:
            logger.warning(f"[Task {task_id}] Redis unavailable: {redis_err}. Halt feature disabled.")
            redis_client = None

        # --- 2. Configuration & Conversion ---
        def safe_convert(key, target_type, default_value, is_tuple=False, expected_len=None):
            value = config.get(key, default_value)
            if value is None: return default_value
            try:
                if is_tuple:
                    if not isinstance(value, (list, tuple)): return tuple(default_value)
                    return tuple(float(v) for v in value)
                return target_type(value)
            except: return default_value

        generations = safe_convert('generations', int, 10)
        population_size = safe_convert('population_size', int, 20)
        model_class = config.get('model_class')
        model_args = config.get('model_args', [])
        model_kwargs_static = config.get('model_kwargs', {})
        eval_config = config.get('eval_config', {})
        
        evolvable_hyperparams_config = config.get('evolvable_hyperparams', {})
        hyperparam_keys = list(evolvable_hyperparams_config.keys())
        num_hyperparams = len(hyperparam_keys)

        # GA Params
        selection_strategy = safe_convert("selection_strategy", str, "nsga2")
        crossover_operator = safe_convert("crossover_operator", str, "one_point")
        mutation_operator = safe_convert("mutation_operator", str, "gaussian")
        mutation_rate = safe_convert('mutation_rate', float, 0.1)
        mutation_strength = safe_convert('mutation_strength', float, 0.05)
        hyperparam_mutation_strength = safe_convert('hyperparam_mutation_strength', float, 0.02)
        uniform_mutation_range = safe_convert('uniform_mutation_range', tuple, (-1.0, 1.0), is_tuple=True)
        elitism_count = safe_convert("elitism_count", int, 1)

        # Dynamic Mutation Params
        use_dynamic_mutation_rate = safe_convert('use_dynamic_mutation_rate', bool, False)
        dynamic_mutation_heuristic = safe_convert('dynamic_mutation_heuristic', str, 'time_decay')
        initial_mutation_rate = safe_convert('initial_mutation_rate', float, mutation_rate)
        final_mutation_rate = safe_convert('final_mutation_rate', float, 0.01)
        diversity_threshold_low = safe_convert('diversity_threshold_low', float, 0.1)
        mutation_rate_increase_factor = safe_convert('mutation_rate_increase_factor', float, 1.5)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        task_eval_func = load_task_eval_function(STANDARD_EVAL_SCRIPT_PATH if use_standard_eval else task_evaluation_path)

        # --- 3. Initialization ---
        placeholder_hparams = {k: (v['range'][0]+v['range'][1])/2 for k,v in evolvable_hyperparams_config.items()}
        ref_model = load_pytorch_model(model_definition_path, model_class, initial_weights_path, device, *model_args, **{**model_kwargs_static, **placeholder_hparams})
        initial_weights = flatten_weights(ref_model)
        del ref_model

        population = []
        for i in range(population_size):
            h_vals = np.array([random.uniform(c['range'][0], c['range'][1]) for c in evolvable_hyperparams_config.values()])
            w_vals = initial_weights.copy() if i == 0 else mutate_weights_gaussian(initial_weights, initial_mutation_rate, mutation_strength, 0)
            population.append(np.concatenate((h_vals, w_vals)))

        # History and Best Tracking
        history = {'best_fitness': [], 'avg_fitness': [], 'diversity': [], 'front_0_size': []}
        best_chromosome_overall = population[0].copy()
        current_mutation_rate = initial_mutation_rate

        # --- 4. Evolution Loop (NSGA-II) ---
        for gen in range(generations):
            gen_num = gen + 1
            
            # --- Redis Halt Check ---
            if redis_client and redis_client.exists(halt_key):
                logger.warning(f"Halt signal detected for task {task_id}.")
                redis_client.delete(halt_key)
                return {'status': 'HALTED', 'history': history}

            # A. Multi-Objective Evaluation
            # Returns matrix: [pop_size, num_objectives]
            obj_scores = evaluate_population_multi_objective(
                population, model_definition_path, model_class, task_eval_func,
                device, model_args, model_kwargs_static, eval_config,
                num_hyperparams, evolvable_hyperparams_config
            )

            # B. Non-Dominated Sort & Crowding Distance
            fronts = fast_non_dominated_sort(obj_scores)
            ranks = np.zeros(population_size)
            distances = np.zeros(population_size)
            for r_idx, front in enumerate(fronts):
                ranks[front] = r_idx
                if len(front) > 0:
                    distances[front] = calculate_crowding_distance(obj_scores, front)

            # C. Update Metrics
            diversity = calculate_population_diversity(population, num_hyperparams)
            # Track primary objective (usually Accuracy at index 0) for your existing graphs
            max_fit = np.max(obj_scores[:, 0])
            avg_fit = np.mean(obj_scores[:, 0])
            
            history['best_fitness'].append(float(max_fit))
            history['avg_fitness'].append(float(avg_fit))
            history['diversity'].append(diversity)
            history['front_0_size'].append(len(fronts[0]))

            # Track a representative "best" from the first Pareto front
            best_idx_in_front = fronts[0][0]
            best_chromosome_overall = population[best_idx_in_front].copy()

            self.update_state(state='PROGRESS', meta={
                'progress': gen_num / generations,
                'message': f"Gen {gen_num}: Front 0 size: {len(fronts[0])} | Diversity: {diversity:.3f}",
                'history': history
            })

            # D. Dynamic Mutation Rate Adjustment
            if use_dynamic_mutation_rate:
                if dynamic_mutation_heuristic == 'time_decay':
                    current_mutation_rate = initial_mutation_rate - (initial_mutation_rate - final_mutation_rate) * (gen/generations)
                elif dynamic_mutation_heuristic == 'diversity_based' and diversity < diversity_threshold_low:
                    current_mutation_rate = mutation_rate * mutation_rate_increase_factor
                else: current_mutation_rate = mutation_rate

            # E. Selection (NSGA-II Crowded Comparison)
            parents = select_parents_nsga2(population, ranks, distances, population_size)

            # F. Reproduction (Elitism + Crossover + Mutation)
            next_population = []
            
            # NSGA-II Elitism: Keep the best individuals from the first Pareto Front
            for i in range(min(elitism_count, len(fronts[0]))):
                next_population.append(population[fronts[0][i]].copy())

            while len(next_population) < population_size:
                p1, p2 = random.sample(parents, 2)
                
                # Crossover
                if crossover_operator == "uniform": c1, c2 = crossover_uniform(p1, p2, num_hyperparams)
                elif crossover_operator == "average": c1, c2 = crossover_average(p1, p2, num_hyperparams)
                else: c1, c2 = crossover_one_point(p1, p2, num_hyperparams)
                
                # Mutation
                for child in [c1, c2]:
                    if len(next_population) < population_size:
                        m_child = mutate_hyperparams_gaussian(child, hyperparam_mutation_strength, num_hyperparams)
                        if mutation_operator == "uniform_random":
                            m_child = mutate_weights_uniform_random(m_child, current_mutation_rate, uniform_mutation_range, num_hyperparams)
                        else:
                            m_child = mutate_weights_gaussian(m_child, current_mutation_rate, mutation_strength, num_hyperparams)
                        next_population.append(m_child)
            
            population = next_population

        # --- 5. Finalize & Save Best ---
        final_hparams = decode_hyperparameters(best_chromosome_overall[:num_hyperparams], hyperparam_keys, evolvable_hyperparams_config)
        final_model = load_pytorch_model(model_definition_path, model_class, None, device, *model_args, **{**model_kwargs_static, **final_hparams})
        load_weights_from_flat(final_model, best_chromosome_overall[num_hyperparams:])
        
        final_path = os.path.join(RESULT_DIR, f"evolved_{task_id}.pth")
        torch.save(final_model.state_dict(), final_path)

        # Cleanup
        for f in [model_definition_path, task_evaluation_path, initial_weights_path]:
            if f and os.path.exists(f): os.remove(f)

        return {'status': 'SUCCESS', 'model_path': final_path, 'best_hyperparameters': final_hparams, 'history': history}

    except SoftTimeLimitExceeded:
        self.update_state(state='HALTED', meta={'message': 'Time limit hit.'})
    except Exception as e:
        logger.error(f"Task Failed: {e}", exc_info=True)
        self.update_state(state='FAILURE', meta={'error': str(e)})
        raise
    finally:
        if redis_client:
            try:
                redis_client.close()
                logger.info(f"[Task {task_id}] Closed Redis connection.")
            except Exception as close_err:
                logger.error(f"[Task {task_id}] Error closing Redis connection: {close_err}")
        # --- End Redis Close ---