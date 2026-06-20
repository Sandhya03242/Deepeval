from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import AnthropicModel
from deepeval import assert_test
from dotenv import load_dotenv

load_dotenv()

def test_answer_relevancy():
    model=AnthropicModel("claude-sonnet-4-5")

    metric=AnswerRelevancyMetric(model=model,verbose_mode=True)

    test_case=LLMTestCase(
        input="who is the current president of the USA?",
        actual_output="joe biden is the former president. He lives in the white House. I like coffee.")
    assert_test(test_case,[metric])
