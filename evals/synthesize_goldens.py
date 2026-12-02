"""
Generate the goldens test_agent_synthesized.py scores, from the shop's
policies in src/shopease/data/policies.json, and save them to
evals/datasets/synthesized_goldens.json.

Run it once, review the saved goldens, and commit them. Rerun it only to refresh
the dataset: every eval run then scores the same inputs.

Paid: the Synthesizer calls the judge model. Each policy topic (orders,
shipping, returns, refunds) is given as one ready-made context, so DeepEval
embeds nothing and only the judge's API key is needed.

    python -m evals.synthesize_goldens
"""

from deepeval.dataset import EvaluationDataset
from deepeval.synthesizer.synthesizer import Synthesizer

from shopease.data import POLICIES
from evals.common import SYNTHESIZED_GOLDENS, get_judge


def main() -> None:
    goldens = Synthesizer(model=get_judge()).generate_goldens_from_contexts(
        contexts=[list(topic.values()) for topic in POLICIES.values()],
        include_expected_output=True,
        max_goldens_per_context=2,
    )
    path = EvaluationDataset(goldens=goldens).save_as(
        file_type="json",
        directory=str(SYNTHESIZED_GOLDENS.parent),
        file_name=SYNTHESIZED_GOLDENS.stem,
    )
    print(f"Saved {len(goldens)} goldens to {path}")


if __name__ == "__main__":
    main()
