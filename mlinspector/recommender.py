#Why, use cases, suggesions for that particular model
from .evaluater import evaluater

def recommend_model(data, target: str, model_type: str = "all") -> dict:
    results = evaluater(data, target, model_type=model_type)

    if not results:
        raise ValueError("evaluater() returned no results — nothing to recommend from.")

    # figure out task type from any one result (they're all the same task type)
    sample_result = next(iter(results.values()))
    task_type = sample_result["task_type"]
    metric_key = "accuracy" if task_type == "classification" else "r2"

    scores = {}
    for model_name, result in results.items():
        metrics = result.get("metrics", {})
        if metric_key not in metrics:
            continue  # skip a model that didn't report the expected metric
        scores[model_name] = metrics[metric_key]

    if not scores:
        raise ValueError(f"No model reported the expected metric '{metric_key}'.")

    ranking = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_model, best_score = ranking[0]

    return {
        "best_model": best_model,
        "best_score": best_score,
        "metric_used": metric_key,
        "task_type": task_type
    }