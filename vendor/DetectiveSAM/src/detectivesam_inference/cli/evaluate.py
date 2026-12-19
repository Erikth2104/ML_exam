from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from detectivesam_inference import Evaluation, iter_predictions
from detectivesam_inference.reporting import write_evaluation
from detectivesam_inference.runtime import DetectiveSAMRunner, get_repo_root
from detectivesam_inference.visualization import save_prediction_outputs

from ._model import add_model_options, model_spec


def parse_args() -> argparse.Namespace:
    repo_root = get_repo_root()
    parser = argparse.ArgumentParser(
        description="Evaluate DetectiveSAM on a dataset root with source/target/mask folders."
    )
    add_model_options(parser)
    parser.add_argument("--dataset-root", default=str(repo_root / "examples" / "cocoglide"))
    parser.add_argument("--output-dir", default=str(repo_root / "outputs" / "eval_demo"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-visualizations", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runner = DetectiveSAMRunner(checkpoint_path=model_spec(args), device=args.device)
    root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    predictions = iter_predictions(
        runner,
        root,
        threshold=args.threshold,
        max_samples=args.max_samples,
        require_masks=False,
    )
    scores = []
    for index, item in enumerate(tqdm(predictions, desc="Evaluating", unit="image")):
        scores.append(item.score)
        if index < args.num_visualizations:
            save_prediction_outputs(
                output_dir=output_dir / "visualizations",
                name=item.sample.name,
                source_image=item.sample.source_image,
                target_image=item.sample.target_image,
                probability_map=item.prediction.probability,
                pred_mask=item.prediction.pred_mask,
                gt_mask=item.truth,
            )
    result = Evaluation(tuple(scores))
    write_evaluation(
        result,
        output_dir,
        checkpoint=runner.checkpoint_path,
        dataset_root=root,
        threshold=args.threshold,
    )
    print(json.dumps(result.summary(), indent=2))
    print(f"Detailed results written to {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
